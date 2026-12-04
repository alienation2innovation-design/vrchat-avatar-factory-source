"""The full upstream replay (tools/phase/trousers_full_replay.replay, no writer gate, no repo geometry file) that ALSO keeps the in-memory artifacts in a scratch pickle, so the exact replayed bytes can be measured and rendered afterwards.
Diagnostic keeper only: the report it writes is the replay's own; the pickle is scratch, never a candidate.

python -B docs/r14/evidence/f4/support-trace/replay_and_keep.py REPORT.json ARTIFACTS.pkl [--midline-off]"""
import json
import pickle
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import s6t_make as MK, s6t_run as T, trousers_full_replay as FR     # noqa: E402

FLAGS = ["--intent", "contracts/components/lord-z/intent/trousers.json", "--out", "C:/Users/developer/AppData/Local/Temp/claude/cycle3/keep-nowrite", "--lobe-seeds", "C:/s/t3/seeds.npz", "--hybrid-off", "0.0038", "--h0", "0.012", "--h1", "0.035",
         "--snap", "0.014", "0.034", "--eps", "0.3", "--source-fit", "--registration", "landmark-piecewise", "--crotch-offset", "-0.0045", "--notch-hold", "--env-cap", "0.5:0.075,0.62:0.032,0.74:0.012,0.9:0.005",
         "--layer-cap", "0.007,0.55,0.70", "--budget", "10500", "--profile-over", json.dumps({"z_smooth": 2, "th_dilate": 1, "clear_ramp": [[0.45, 0.02], [0.6, 0.01], [0.72, 0.0038]]})]
kept = []
orig = T.run_t


def wrapper(**kw):
    r = orig(**kw)
    kept.append({"artifacts": r["artifacts"], "V2": r.get("V2"), "loF": r.get("loF")})
    return r


T.run_t = wrapper
kw = MK.build_run_args(MK.make_parser().parse_args(FLAGS))
refused = FR.local_evidence_problems(kw)
if refused:
    raise SystemExit("full replay refused, no complete local check accepted for this invocation and code: " + "; ".join(refused))
report = FR.replay(kw)
Path(sys.argv[1]).write_text(FR._json(report) + chr(10), encoding="utf-8", newline=chr(10))
if kept:
    Path(sys.argv[2]).write_bytes(pickle.dumps(kept[0]["artifacts"], protocol=4))
print(json.dumps({"replay_completed": report["replay_completed"], "qualification": report["qualification"]}, indent=1)[:2500])
