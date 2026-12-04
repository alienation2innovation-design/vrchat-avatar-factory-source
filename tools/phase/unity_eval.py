"""Y1 evaluation loop: one candidate FBX -> the Unity eval project -> T-pose reference with the measured arm roll -> PoseDump -> host detectors.

    python -m tools.phase.unity_eval <tag> <fbx> [--project <dir>] [--roll-left 18.7 --roll-right -17.1] [--out <dir>] [--skip-fbx-copy]

Steps (each Unity run is -batchmode -nographics, about a minute): copy the FBX over Assets/LordZ/Model/lord-z.fbx of the eval project; `TPoseSkeleton.Run` (rebuild the importer skeleton from the
live model, lay the arms on the lateral axis, apply the upper-arm reference roll); `PoseDump.Run` over tools/phase/pose_spec.py poses; `ArmDivergence.Run`; then host side:
avatar_skeleton_check, roundtrip_gate.check_dump, belly_area.measure.
Writes everything under <out>/ (default C:/s/eval/<tag>) and prints one JSON summary.  The eval project is a scratch copy of the ship Unity project; it never touches the registered r5/r6 projects.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.phase import avatar_skeleton_check, belly_area, pose_spec, roundtrip_gate  # noqa: E402

UNITY = r"C:\Program Files\Unity\Hub\Editor\2022.3.22f1-x86_64\Editor\Unity.exe"
DEFAULT_PROJECT = Path("C:/Projects/vrchat-avatar-factory/builds/_unity/lord-z-ship-r7")


def unity(project, method, log, env, outputs):
    """the shared runner: lock + Unity lease + compile preflight + watchdog + evidence-based outcome.  `outputs` are the files the method must write; the imported model is the candidate: the run counts only if they
    were written during THIS run and the model bytes did not change under it (unity_run.bind_outputs)"""
    from tools.runtime_probe import unity_run
    r = unity_run.run_project_job(project, method, log, batch=True, timeout=1500, env=dict(os.environ, **env), editor_path=UNITY,
                                  candidate=Path(project) / "Assets" / "LordZ" / "Model" / "lord-z.fbx", outputs=outputs, identity={"operation": method})
    if r.get("status") != "COMPLETED":
        raise SystemExit("Unity %s did not complete: %s %s (%s), see %s" % (method, r.get("status"), r.get("cause") or "", "; ".join(r.get("errors") or r.get("evidence") or [])[:300], log))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("fbx")
    ap.add_argument("--project", default=str(DEFAULT_PROJECT))
    ap.add_argument("--roll-left", default="18.7")
    ap.add_argument("--roll-right", default="-17.1")
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-fbx-copy", action="store_true")
    a = ap.parse_args(argv)
    proj = Path(a.project)
    out = Path(a.out or "C:/s/eval/%s" % a.tag)
    out.mkdir(parents=True, exist_ok=True)
    ed = proj / "Assets" / "Editor"
    for name in ("TPoseSkeleton", "PoseDump", "ArmDivergence"):
        shutil.copy(REPO / "tools" / "phase" / (name + ".cs.txt"), ed / (name + ".cs"))
    if not a.skip_fbx_copy:
        shutil.copy(a.fbx, proj / "Assets" / "LordZ" / "Model" / "lord-z.fbx")
    unity(proj, "TPoseSkeleton.Run", out / "tpose.log", {"AF_TPOSE": "1", "AF_ROLL_L": a.roll_left, "AF_ROLL_R": a.roll_right, "AF_STALE": "0"}, [proj / "tpose-skeleton.json", proj / "imported-arm-frames.json"])
    spec = out / "pose-spec.json"
    spec.write_text(json.dumps({"poses": pose_spec.poses()}), "utf-8")
    dump = out / "dump"
    unity(proj, "PoseDump.Run", out / "posedump.log", {"AF_POSE_SPEC": str(spec), "AF_POSE_OUT": str(dump)}, [dump / "meta.json"])
    unity(proj, "ArmDivergence.Run", out / "armdiv.log", {}, [proj / "arm-divergence.json"])
    shutil.copy(proj / "arm-divergence.json", out / "arm-divergence.json")
    meta = json.loads((dump / "meta.json").read_text("utf-8"))
    sk = avatar_skeleton_check.check(json.loads((out / "arm-divergence.json").read_text("utf-8")))
    res = {"tag": a.tag, "fbx": a.fbx, "skeleton": {k: sk[k] for k in ("result", "compared", "tolerance_mm")},
           "roundtrip": roundtrip_gate.check_dump(meta), "belly": belly_area.measure(dump)}
    (out / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"tag": a.tag, "skeleton": res["skeleton"]["result"], "roundtrip": res["roundtrip"]["result"], "belly": res["belly"]["result"],
                      "worst_belly": res["belly"]["worst_belly"], "worst_deltoid": res["belly"]["worst_deltoid"]}))
    return res


if __name__ == "__main__":
    main()
