"""Capture the shell exactly as it enters the silhouette-shaping stage (the production chain in memory with shape_cfg['profile'] off: registration, profile, standoff, envelope, pre-port clearance, port, lobe flatten), so
shaping variants can be tried offline in seconds.  No writer gate, no geometry file in the repo; the capture goes to the scratch pickle given.

python -B docs/r14/evidence/f4/support-trace/silhouette_capture.py OUT.pkl
"""
import json
import pickle
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import s6t_make as MK, s6t_run as T     # noqa: E402

FLAGS = ["--intent", "contracts/components/lord-z/intent/trousers.json", "--out", "C:/Users/developer/AppData/Local/Temp/claude/cycle3/cap-nowrite", "--lobe-seeds", "C:/s/t3/seeds.npz", "--hybrid-off", "0.0038", "--h0", "0.012", "--h1", "0.035",
         "--snap", "0.014", "0.034", "--eps", "0.3", "--source-fit", "--registration", "landmark-piecewise", "--crotch-offset", "-0.0045", "--notch-hold", "--env-cap", "0.5:0.075,0.62:0.032,0.74:0.012,0.9:0.005",
         "--layer-cap", "0.007,0.55,0.70", "--budget", "10500", "--profile-over", json.dumps({"z_smooth": 2, "th_dilate": 1, "clear_ramp": [[0.45, 0.02], [0.6, 0.01], [0.72, 0.0038]]})]
kw = MK.build_run_args(MK.make_parser().parse_args(FLAGS))
shape_cfg = dict(kw["shape_cfg"])
ease = shape_cfg["ease"]
shape_cfg["profile"] = False                      # stop BEFORE the silhouette stage
kw["shape_cfg"] = shape_cfg
r = T.preflight(**kw)
cap = {k: r[k] for k in ("Ws", "G", "keep", "W", "BV", "BF", "y0", "lm", "root", "port")}
cap["ease"], cap["shape_cfg_full"], cap["z_out"] = ease, MK.build_run_args(MK.make_parser().parse_args(FLAGS))["shape_cfg"], kw["shape_cfg"].get("z_out")
cap["refusals"] = r["refusals"]
Path(sys.argv[1]).write_bytes(pickle.dumps(cap, protocol=4))
print("captured", {k: getattr(v, "shape", None) for k, v in cap.items() if hasattr(v, "shape")}, "refusals", len(cap["refusals"]))
