"""HOST DIAGNOSTIC (no writer, no Blender, no candidate bytes, no render): the first fit stages of the saved cycle-2 a2 source under different ring-family fade windows, each stage checked for local damage.
profile -> standoff safeguard -> billow envelope, exactly the writer's order and production functions.  python -B docs/r14/evidence/f4/support-trace/chain_diagnostic.py"""
import copy, json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
src = open(Path(__file__).with_name("window_diagnostic.py"), encoding="utf-8").read().split("out = {")[0]
src = src.replace("REPO = Path(__file__).resolve().parents[5]", "REPO = Path(%r)" % str(REPO)).replace('OUT = Path(__file__).with_name("window-diagnostic.json")', "OUT = None")
exec(compile(src, "diag", "exec"))
from tools.phase import s6_hybrid as HY, s6t_envelope as EV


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

h = r["hybrid"]
env = h["envelope"]
layer = (env["layer_cap"]["T0_m"], env["layer_cap"]["z0"], env["layer_cap"]["z1"])
bo = HY.BodyOffset(bv, bf)
OUT = Path(__file__).with_name("chain-diagnostic.json")
CONTINUE = "--continue" in sys.argv
variants = {
    "A_legs_to_0.70__pelvis_0.82_0.90__standoff_as_run": dict(z_leg_hi=0.70, z_pel_lo=0.82, leg_fade=(0.62, 0.70), pel_fade=(0.82, 0.90)),
    "B_legs_to_0.70__pelvis_0.82_0.90__standoff_0.70_0.80": dict(z_leg_hi=0.70, z_pel_lo=0.82, leg_fade=(0.62, 0.70), pel_fade=(0.82, 0.90), hyb=(0.80, 0.70)),
    "C_legs_to_0.78__pelvis_0.82_0.90__standoff_0.70_0.80": dict(z_leg_hi=0.78, z_pel_lo=0.82, leg_fade=(0.70, 0.78), pel_fade=(0.82, 0.90), hyb=(0.80, 0.70)),
    "D_legs_to_0.70__pelvis_0.84_0.92__standoff_0.60_0.80": dict(z_leg_hi=0.70, z_pel_lo=0.84, leg_fade=(0.62, 0.70), pel_fade=(0.84, 0.92), hyb=(0.80, 0.60)),
}
report = {"kind": "HOST_DIAGNOSTIC_NO_CANDIDATE", "variants": {}}
for name, over in variants.items():
    params = copy.deepcopy(base)
    params.update({k: v for k, v in over.items() if k != "hyb"})
    rec = {"params": {k: v for k, v in over.items()}}
    prior = w.copy()
    try:
        model = PR.build(w[used], bv, parts, params, BF=bf)
        Ws = w.copy()
        Ws[used] = PR.apply(w[used], model)
    except (PR.ProfileSupportError, ValueError) as exc:
        rec["profile"] = {"status": "REFUSED", "reason": str(exc)}
        report["variants"][name] = rec
        print(name, "profile REFUSED:", str(exc)[:90], flush=True)
        continue
    stages = []
    def check(label, a, b):
        try:
            rep = DI.require_intact(a, b, gk, stage=label, flatten_zone=(h["z_zero"], 2.0))
            stages.append({"stage": label, "pass": True, "max_edge_stretch": rep["max_edge_stretch"], "collapsed": rep["newly_collapsed_faces"]})
            return True
        except DI.DeformationError as exc:
            stages.append({"stage": label, "pass": False, "problems": exc.report["problems"], "max_edge_stretch": exc.report.get("max_edge_stretch")})
            return False
    ok = check("profile", prior, Ws) or CONTINUE            # --continue: diagnostic only, run the later stages on a profile the guard would refuse, to find the NEXT damaging operation
    if ok:
        p2 = Ws.copy()
        zf, zz = over.get("hyb", (h["z_full"], h["z_zero"]))
        Ws, enf = HY.enforce_standoff(Ws, bv, bf, h["off_m"], zf, zz, bo=bo, snap=h.get("snap"), eps=h.get("eps", 0.0))
        ok = check("standoff", p2, Ws) or CONTINUE
    if ok:
        p3 = Ws.copy()
        try:
            Ws, einfo = EV.cap_outer_standoff(Ws, bo, env["knots"], layer_cap=layer, faces=gk)
            ok = check("envelope", p3, Ws)
        except DI.DeformationError as exc:
            stages.append({"stage": "envelope", "pass": False, "problems": exc.report["problems"], "max_edge_stretch": exc.report.get("max_edge_stretch"), "newly_collapsed_faces": exc.report.get("newly_collapsed_faces")})
            Ws = p3
    rec["stages"] = stages
    rec["outline_mm"] = outline(Ws)
    rec["max_lateral_slope"] = slopes(rec["outline_mm"])
    # remaining intrusion after the chain
    _, i = bo.tree.query(Ws[used])
    sd = ((Ws[used] - bo.S[i]) * bo.N[i]).sum(1) * 1000
    far = np.hypot(Ws[used][:, 0] - txy[0], Ws[used][:, 1] - txy[1]) > 0.09
    band = far & (Ws[used][:, 2] > 0.5) & (Ws[used][:, 2] < 1.0)
    rec["inside_pct_z0.5_1.0"] = round(float((sd[band] < 0).mean() * 100), 2)
    report["variants"][name] = rec
    print(name, [(s["stage"], s["pass"], round(s["max_edge_stretch"], 2) if s.get("max_edge_stretch") else None) for s in stages], "lat-slope", rec["max_lateral_slope"], "inside%", rec["inside_pct_z0.5_1.0"], flush=True)
OUT.write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
