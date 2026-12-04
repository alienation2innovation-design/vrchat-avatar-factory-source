"""Capture the shell exactly as it enters source-fit (production chain through shaping, flap easing included, in memory) into a scratch pickle, so source-fit variants can be tried offline.
python -B source_fit_capture.py OUT.pkl"""
import json, pickle, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
import numpy as np
from tools.phase import s6t_make as MK, s6t_run as T      # noqa: E402
FLAGS = ["--intent", "contracts/components/lord-z/intent/trousers.json", "--out", "C:/Users/developer/AppData/Local/Temp/claude/cycle3/sfc-nowrite", "--lobe-seeds", "C:/s/t3/seeds.npz", "--hybrid-off", "0.0038", "--h0", "0.012", "--h1", "0.035",
         "--snap", "0.014", "0.034", "--eps", "0.3", "--source-fit", "--registration", "landmark-piecewise", "--crotch-offset", "-0.0045", "--notch-hold", "--env-cap", "0.5:0.075,0.62:0.032,0.74:0.012,0.9:0.005",
         "--layer-cap", "0.007,0.55,0.70", "--budget", "10500", "--profile-over", json.dumps({"z_smooth": 2, "th_dilate": 1, "clear_ramp": [[0.45, 0.02], [0.6, 0.01], [0.72, 0.0038]]})]
kw = MK.build_run_args(MK.make_parser().parse_args(FLAGS))
r = T.preflight(**kw)
used, inv2 = np.unique(r["Fh"].reshape(-1), return_inverse=True)
Path(sys.argv[1]).write_bytes(pickle.dumps({"hV": r["Ws"][used], "hF": inv2.reshape(-1, 3), "BV": r["BV"], "BF": r["BF"], "law": kw["hybrid"]["source_fit_law"]}, protocol=4))
print("captured", len(used))
