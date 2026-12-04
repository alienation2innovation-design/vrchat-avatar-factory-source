"""Save every shaping-chain stage output of the writer (in memory, no candidate, no ledger row) with the original generation in the registered frame, for the damage-origin trace.
python -B stage_snapshots.py OUT.pkl"""
import json, pickle, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import s6t_make as MK, s6t_run as T

out = Path("C:/Users/developer/AppData/Local/Temp/claude/cycle3/trace/preflight-out"); out.mkdir(parents=True, exist_ok=True)
FLAGS = ["--intent", "contracts/components/lord-z/intent/trousers.json", "--out", str(out), "--lobe-seeds", "C:/s/t3/seeds.npz", "--hybrid-off", "0.0038", "--h0", "0.012", "--h1", "0.035", "--snap", "0.014", "0.034", "--eps", "0.3", "--source-fit",
         "--registration", "landmark-piecewise", "--crotch-offset", "-0.0045", "--notch-hold", "--env-cap", "0.5:0.075,0.62:0.032,0.74:0.012,0.9:0.005", "--layer-cap", "0.007,0.55,0.70", "--budget", "10500",
         "--profile-over", json.dumps({"z_smooth": 2, "th_dilate": 1, "clear_ramp": [[0.45, 0.02], [0.6, 0.01], [0.72, 0.0038]]})]
r = T.preflight(**MK.build_run_args(MK.make_parser().parse_args(FLAGS)))
keep_ = {k: r[k] for k in ("W", "G", "keep", "inv", "F", "Ws") if k in r}
keep_["snaps"] = r["snaps"]
keep_["keys"] = sorted(r.keys())
Path(sys.argv[1]).write_bytes(pickle.dumps(keep_, protocol=4))
print("stages", list(r["snaps"]), "keys", sorted(r.keys()))
