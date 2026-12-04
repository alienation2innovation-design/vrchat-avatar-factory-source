"""Validate the proposed T12 replacement checks (tools/phase/crotch_junction.py) on the original source, the current corrected replay, earlier candidates with real webs, and a web inserted into the replay.  Report only.

python -B docs/r14/evidence/f4/support-trace/crotch_junction_validate.py REPLAY_ARTIFACTS.pkl OUT.json"""
import io
import json
import pickle
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import crotch_junction as CJ, trousers_instruments as TI, s6t_run as RUN, s6_shell as SH     # noqa: E402

TMP = Path("C:/Users/developer/AppData/Local/Temp/claude")
art = pickle.loads(Path(sys.argv[1]).read_bytes())
z = np.load(io.BytesIO(art["trousers.npz"]))
RV, RF = z["V"].astype(float), z["F"]
sets = {"current_corrected_replay": (RV, RF)}
w = RV.copy()
m = (np.abs(w[:, 0]) < 0.02) & (w[:, 2] > 0.69) & (w[:, 2] < 0.71)
w[m, 0] = 0.0                                         # inserted web: the inner walls of both legs pulled onto the midline over z 0.69-0.71
sets["replay_with_a_web_inserted_at_z_0.70"] = (w, RF)
for name, p in (("cycle3_a3_final_REJECTED", TMP / "cycle3/a3-finish/trousers.npz"), ("cycle3_a3_prefit_REJECTED", TMP / "cycle3/a3-finish/trousers.prefit.npz"), ("cycle3_a2_prefit_REJECTED", TMP / "cycle3/a2/trousers.prefit.npz"),
                ("cycle2_a2_prefit_REJECTED", TMP / "cycle2/a2/trousers.prefit.npz"), ("cycle2_a1_prefit_REJECTED", TMP / "cycle2/a1/trousers.prefit.npz")):
    if p.is_file():
        d = np.load(p)
        sets[name] = (d["V"].astype(float), d["F"])
rep = json.loads((REPO / "docs/reviews/trousers-wave-correction-2026-10-25/full-replay-02.json").read_text())["receipt"]
Vs, Fs = TI.aligned_raw_source(rep)
Ws, inv, G = RUN.weld_map(Vs, Fs)
keep, _ = SH.open_generation(Ws, G, rep["registration"]["anchors"], None)
sets["original_registered_source"] = (Ws, G[keep])
out = {}
for name, (V, F) in sets.items():
    mm = CJ.measure(V, F, 0.30)
    g = mm["leg_gap"]
    out[name] = {"first_centre_plane_crossing_z": mm["first_centre_plane_crossing_z"], "join_z_contour_connectivity": mm["join_z_contour_connectivity"], "wedge": {k: v for k, v in g.items() if k != "rows"},
                 "ratio_profile": [(r["z"], None if r["ratio"] is None else round(r["ratio"], 3)) for r in g["rows"]][::6]}
    print(name, mm["first_centre_plane_crossing_z"], mm["join_z_contour_connectivity"], g["status"], None if g.get("min_gap_over_required") is None else round(g["min_gap_over_required"], 3), g.get("min_gap_mm"), flush=True)
Path(sys.argv[2]).write_text(json.dumps(out, indent=1, default=float) + chr(10), encoding="utf-8", newline=chr(10))
