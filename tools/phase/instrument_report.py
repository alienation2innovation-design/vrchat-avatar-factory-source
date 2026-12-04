"""AC-2: run the honest instruments (exact distance, nearest-layer standoff, OUTER envelope / stack thickness, net applied displacement prefit -> final) over a SAVED piece, read-only, and report.  Reports; never tunes.

    python -m tools.phase.instrument_report <piece_dir> <trousers|sash|panel> [--out file.json]

The net displacement here is prefit -> final on the same vertex indices (a saved receipt without a ledger carries no per-stage path; new runs record one in fit.displacement).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.phase import displacement as DP
from tools.phase import s6_hybrid as HY
from tools.phase import s6_shell as SH
from tools.phase import s6t_run as T

BODY = "C:/s/z1/lod-z2.npz"
ZONES = {"trousers": {"standoff": (0.79, 0.90), "top_margin": 0.015, "fitted_z": 0.79}, "sash": {"standoff": (0.955, 1.0), "top_margin": 0.02, "fitted_z": 0.935}}


def report(d, piece):
    d = Path(d)
    z = np.load(d / (piece + ".npz"))
    V, F = z["V"].astype(float), z["F"]
    pre = np.load(d / (piece + ".prefit.npz"))
    b = np.load(BODY)
    BV, BF = b["V"].astype(float), b["F"]
    parts = T.body_parts()
    tail = BV[parts["tail"]]
    txy = tail[tail[:, 2] > tail[:, 2].max() - 0.03].mean(0)[:2]
    zc = ZONES[piece]
    rec = {"piece_dir": str(d), "piece": piece, "npz_sha256": hashlib.sha256((d / (piece + ".npz")).read_bytes()).hexdigest(), "triangles": int(len(F))}
    st = HY.fitted_standoff(V, F, BV, BF, zc["standoff"][0], zc["standoff"][1], exclude_xy=txy, top_margin_m=zc["top_margin"])
    rec["nearest_layer_standoff"] = {k: st[k] for k in ("max_mm", "p95_mm", "median_mm", "pass", "samples")}
    lim = HY.ENVELOPE_LIMITS.get(piece, HY.ENVELOPE_LIMITS["sash"])
    env = HY.outer_envelope(V, F, BV, BF, zc["standoff"][0], zc["standoff"][1], lim["outer_max_mm"], lim["thickness_max_mm"], exclude_xy=txy, top_margin_m=zc["top_margin"])
    rec["outer_envelope"] = {k: env.get(k) for k in ("outer_max_mm", "outer_p95_mm", "thickness_max_mm", "thickness_p95_mm", "uncovered", "samples", "samples_over_outer_limit", "limits", "pass")}
    if len(pre["V"]) == len(V):
        led = DP.Ledger(pre["V"].astype(float))
        led.step("prefit->final (net)", V)
        W, inv, G = T.weld_map(V, F)
        rep = led.report(DP.zones_for(V, SH.boundary_loops(F), zc["fitted_z"]), cap_mm=T.PUSH_CAP_MM)
        rec["net_displacement"] = {"cap_mm": rep["cap_mm"], "zones": rep["zones"], "pass": rep["pass"]}
    else:
        rec["net_displacement"] = {"pass": False, "problem": "prefit and final have different vertex counts (the clean-up changed the topology): the ledger was not recorded"}
    rec["all_pass"] = bool(rec["nearest_layer_standoff"]["pass"] and rec["outer_envelope"]["pass"] and rec["net_displacement"]["pass"])
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("piece_dir")
    ap.add_argument("piece", choices=sorted(ZONES))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    r = report(a.piece_dir, a.piece)
    print(json.dumps(r, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1), encoding="utf-8", newline="\n")
    return r


if __name__ == "__main__":
    main()
