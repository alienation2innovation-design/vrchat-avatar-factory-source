"""In-RAM experiment (no writer gate, no geometry file): the full upstream replay with the silhouette shift table smoothed by SIGMA bins along z (ease.smooth_sigma), to test whether the T16 roughness the stage observer attributes to
silhouette shaping (1.3% before, 7.8-8.8% after) is the unsmoothed per-height table.  Diagnostic only: ease.smooth_sigma is not part of the bound intent plan, so a run that uses it cannot qualify an attempt.

python -B docs/r14/evidence/f4/support-trace/silhouette_sigma_experiment.py SIGMA OUT.json
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import s6t_make as MK, trousers_full_replay as FR     # noqa: E402

sigma, out = float(sys.argv[1]), Path(sys.argv[2])
FLAGS = ["--intent", "contracts/components/lord-z/intent/trousers.json", "--out", "C:/Users/developer/AppData/Local/Temp/claude/cycle3/exp-nowrite", "--lobe-seeds", "C:/s/t3/seeds.npz", "--hybrid-off", "0.0038", "--h0", "0.012", "--h1", "0.035",
         "--snap", "0.014", "0.034", "--eps", "0.3", "--source-fit", "--registration", "landmark-piecewise", "--crotch-offset", "-0.0045", "--notch-hold", "--env-cap", "0.5:0.075,0.62:0.032,0.74:0.012,0.9:0.005",
         "--layer-cap", "0.007,0.55,0.70", "--budget", "10500", "--profile-over", json.dumps({"z_smooth": 2, "th_dilate": 1, "clear_ramp": [[0.45, 0.02], [0.6, 0.01], [0.72, 0.0038]]})]
parser = MK.make_parser()
kw = MK.build_run_args(parser.parse_args(FLAGS))
kw["shape_cfg"]["ease"]["smooth_sigma"] = sigma
report = FR.replay(kw)
m = report.get("measurements") or {}
keep = ("T4_push_cap", "T5_fidelity", "T7_fitted_standoff", "T8_outer_envelope", "T9_cumulative_displacement", "T10b_sample_excess", "T12_crotch_profile", "T15_transition_defects", "T16_tail_opening")
summary = {"sigma": sigma, "replay_completed": report.get("replay_completed"), "error": report.get("error"), "gates": (m.get("gates") if isinstance(m, dict) else None),
           "T15": {k: (m.get("T15_transition_defects") or {}).get(k) for k in ("max_abs_slope", "worst_direction", "worst_z", "shelf_heights")},
           "T16": {k: (m.get("T16_tail_opening") or {}).get(k) for k in ("status", "p90_ratio", "share_over_1mm", "p90_mm")},
           "T12": {k: (m.get("T12_crotch_profile") or {}).get(k) for k in ("bridge_z_m", "bridge_floor_m")}, "topology": report.get("topology"), "candidate_in_memory_sha256": report.get("candidate_in_memory_sha256")}
out.write_text(json.dumps(summary, indent=1, default=str) + chr(10), encoding="utf-8", newline=chr(10))
print(json.dumps(summary, indent=1, default=str)[:3000])
