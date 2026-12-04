"""CYCLE-3 PREFLIGHT (host diagnostic; no writer gate, no ledger row, no geometry file, never a candidate): the writer's whole fit chain on the intent route in memory under the production guards, every stage's refusal collected.
Proves, on the way, that it consumed nothing: the repair ledger status and the files written are compared before and after.

python -B docs/r14/evidence/f4/support-trace/cycle3_preflight.py [--label NAME]      writes cycle3-preflight-<label>.json beside this file."""
import json, subprocess, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import s6t_make as MK, s6t_run as T, repair_launch_gate as RLG

label = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else "run"
if "--root-margin" in sys.argv:                          # experiment: the shared tail-root exclusion margin (garment_support.ROOT_MARGIN_M, 0.04 m as integrated)
    from tools.phase import garment_support as _GS
    _GS.ROOT_MARGIN_M = float(sys.argv[sys.argv.index("--root-margin") + 1])
SCR = Path("C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad")
out = SCR / ("preflight-" + label)
out.mkdir(parents=True, exist_ok=True)
FLAGS = ["--intent", "contracts/components/lord-z/intent/trousers.json", "--out", str(out), "--lobe-seeds", "C:/s/t3/seeds.npz", "--hybrid-off", "0.0038", "--h0", "0.012", "--h1", "0.035", "--snap", "0.014", "0.034", "--eps", "0.3", "--source-fit",
         "--registration", "landmark-piecewise", "--crotch-offset", "-0.0045", "--notch-hold", "--env-cap", "0.5:0.075,0.62:0.032,0.74:0.012,0.9:0.005", "--layer-cap", "0.007,0.55,0.70", "--budget", "10500",
         "--profile-over", json.dumps({"z_smooth": 2, "th_dilate": 1, "clear_ramp": [[0.45, 0.02], [0.6, 0.01], [0.72, 0.0038]]})]
args = MK.make_parser().parse_args(FLAGS)
b = next(x for x in RLG.load_binding()["bindings"])
before = RLG.status(b)
r = T.preflight(**MK.build_run_args(args))
after = RLG.status(b)
files = sorted(p.name for p in out.iterdir())
Ws, G, keep, W, BV, BF = r["Ws"], r["G"], r["keep"], r["W"], r["BV"], r["BF"]
from tools.phase.s6_hybrid import BodyOffset
bo = BodyOffset(BV, BF)
txy = None
from tools.phase import garment_support as GS
from tools.phase.s6t_run import body_parts
txy = GS.tail_root_xy(BV, body_parts())
used = np.unique(G[keep].ravel())


def hw(P, lo):
    far = np.hypot(P[:, 0] - txy[0], P[:, 1] - txy[1]) > 0.09
    m = far & (P[:, 2] >= lo) & (P[:, 2] < lo + 0.01)
    return round(float(np.abs(P[m, 0]).max() * 1000), 1) if m.sum() > 8 else None


rep = {"kind": "HOST_DIAGNOSTIC_NO_CANDIDATE", "label": label, "root_margin_m": __import__("tools.phase.garment_support", fromlist=["x"]).ROOT_MARGIN_M, "args": FLAGS[4:],
       "consumed_nothing": {"ledger_local_used_before_after": [before["local_used"], after["local_used"]], "route_used_before_after": [before["route_used"], after["route_used"]], "files_written_in_out": files,
                            "no_geometry_files": not any(f.endswith((".npz", ".png", ".glb", ".blend")) for f in files)},
       "refusals": [{"stage": x["stage"], "problems": x["problems"], "max_edge_stretch": x.get("max_edge_stretch"), "newly_collapsed_faces": x.get("newly_collapsed_faces"), "flatten_zone_collapsed_faces": x.get("flatten_zone_collapsed_faces"),
                     "flatten_groups": x.get("flatten_zone_groups")} for x in r["refusals"]],
       "stage_integrity": [{"stage": x["stage"], "max_edge_stretch": x.get("max_edge_stretch"), "newly_collapsed_faces": x.get("newly_collapsed_faces"), "flatten_zone_collapsed_faces": x.get("flatten_zone_collapsed_faces"), "collected": x.get("collected", False)} for x in r["stage_integrity"]],
       "tail_port_faces_removed": r["tail_port_faces"], "faces_kept": r["faces_kept"], "garment_fork": r["hybrid_info"].get("garment_fork"),
       "halfwidth_mm_z0.86..0.98": {str(round(z + 0.005, 3)): hw(Ws[used], z) for z in np.round(np.arange(0.86, 0.99, 0.02), 3)}}
np.savez(SCR / ("preflight-" + label + "-arrays.npz"), Ws=Ws, G=G, keep=keep, W=W, port=r["port"], root=r["root"], keep0=r["keep0"], band=r["band"], **{"snap_" + k: v for k, v in r["snaps"].items()})
Path(__file__).with_name("cycle3-preflight-%s.json" % label).write_text(json.dumps(rep, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
print(json.dumps({k: rep[k] for k in ("consumed_nothing", "refusals", "tail_port_faces_removed", "faces_kept", "garment_fork", "halfwidth_mm_z0.86..0.98")}, indent=1, default=float))
