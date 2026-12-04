"""HOST DIAGNOSTIC (cycle 3; no writer, no candidate).  The preflight showed that fading the standoff push toward the tail root (the first fix) removes the stretch but leaves 7,259 faces INSIDE the body around the root, which the tail-port
rule then deletes: a 12,348-face opening (radius up to 122 mm) for a 33 mm tail.  Question: does smoothing the push as a vector FIELD (the cloth-coordinate continuous displacement the envelope already uses) remove the stretch while the push
still brings the cloth out of the body, so the port stays small?

Input: the preflight's profile-stage output (scratch snapshot, label p4).  Variants of the standoff stage: as run, faded, field-smoothed (1-3 rounds).
python -B docs/r14/evidence/f4/support-trace/standoff_smooth_diag.py"""
import json, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import s6_hybrid as HY, s6t_envelope as EV, garment_support as GS
from tools.phase.s6t_run import body_parts

SCR = Path("C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad")
A = np.load(SCR / "preflight-p4-arrays.npz")
G, keep0 = A["G"], A["keep0"]
P1 = A["snap_profile"]
BODY = np.load("C:/s/z1/lod-z2.npz")
BV, BF = BODY["V"].astype(float), BODY["F"]
parts = body_parts()
txy = GS.tail_root_xy(BV, parts)
bo = HY.BodyOffset(BV, BF)
OFF, ZF, ZZ, SNAP, EPS = 0.0038, 0.95, 0.93, (0.014, 0.034), 0.3
Z_BAND = 1.012
F0 = G[keep0]
used = np.unique(F0.ravel())
rep = {"kind": "HOST_DIAGNOSTIC_NO_CANDIDATE", "variants": []}


def metrics(name, Pn):
    Fs = F0[Pn[F0][:, :, 2].max(1) <= Z_BAND]
    e = np.unique(np.sort(np.vstack([Fs[:, [0, 1]], Fs[:, [1, 2]], Fs[:, [2, 0]]]), axis=1), axis=0)
    old = np.linalg.norm(P1[e[:, 0]] - P1[e[:, 1]], axis=1); new = np.linalg.norm(Pn[e[:, 0]] - Pn[e[:, 1]], axis=1)
    ok = old > 1e-8
    ratio = np.divide(new, old, out=np.ones_like(old), where=ok)
    st = ok & (ratio > 4)
    sd = bo.standoff(Pn[used]) * 1000
    cen = Pn[Fs].mean(1)
    near = (np.hypot(cen[:, 0] - txy[0], cen[:, 1] - txy[1]) < 0.13) & (cen[:, 2] > 0.85) & (cen[:, 2] < 0.97)
    fsd = np.stack([bo.standoff(Pn[Fs[:, k]]) for k in range(3)], 1).min(1) * 1000
    far = np.hypot(Pn[used][:, 0] - txy[0], Pn[used][:, 1] - txy[1]) > 0.15
    zz = Pn[used][:, 2]
    fit = far & (zz > 0.95) & (zz < Z_BAND)
    out = {"variant": name, "stretched_gt4x_in_scope": int(st.sum()), "new_gt_3.6mm": int((st & (new > 0.0036)).sum()), "new_mm_max": round(float(new[st].max() * 1000), 1) if st.any() else None,
           "faces_with_a_vertex_inside_the_body_near_the_root(<0 mm)": int((near & (fsd < 0)).sum()), "faces_near_root": int(near.sum()),
           "fitted_zone_far_from_root_standoff_p1_mm": round(float(np.percentile(sd[fit], 1)), 2), "max_move_mm": round(float(np.linalg.norm(Pn - P1, axis=1)[used].max() * 1000), 1)}
    print(json.dumps(out), flush=True)
    rep["variants"].append(out)
    return out


Pa, _ = HY.enforce_standoff(P1, BV, BF, OFF, ZF, ZZ, bo=bo, snap=SNAP, eps=EPS)
metrics("as run (no tail-root handling)", Pa)
Pf, _ = HY.enforce_standoff(P1, BV, BF, OFF, ZF, ZZ, bo=bo, snap=SNAP, eps=EPS, fade_xy=txy, fade_r=(0.06, 0.12))
metrics("faded 60-120 mm (first fix)", Pf)
for cell in (0.01, 0.02):
    for rounds in (1, 2, 3):
        P = P1.copy()
        for k in range(rounds):
            Pn, _ = HY.enforce_standoff(P, BV, BF, OFF, ZF, ZZ, bo=bo, snap=SNAP if k == 0 else None, eps=EPS)         # the layer compression (snap) is not idempotent: only the first round applies it
            D = Pn - P
            moving = np.flatnonzero(np.abs(D).sum(1) > 0)
            Ds = np.zeros_like(D)
            Ds[used] = EV.continuous_displacement(P[used], D[used], cell)
            P = P + Ds
        metrics("field-smoothed, cell %d mm, %d round(s)" % (cell * 1000, rounds), P)
Path(__file__).with_name("standoff-smooth-diag.json").write_text(json.dumps(rep, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
