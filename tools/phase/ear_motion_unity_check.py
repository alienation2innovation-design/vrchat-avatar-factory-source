"""Reproducible EAR-BONE-MOTION check on the IMPORTED renderers of one ship candidate (Lord Z dr-0439, 2026-11-04: dental geometry beneath the chin while moving
side to side; cause = ear-bone weights on the chin skin + PhysBone-driven ears).  Codex's correction (2026-11-04): the head/speech pose set drives no ear, so it
cannot verify the removal of an ear-driven defect.  This runner makes BOTH halves on the exact runtime prefab the bundle carries, keeps them apart, and binds them
to the candidate:

  1. DETERMINISTIC (PoseDump, batch): tools/phase/pose_spec.head_and_ear_poses() -- head/neck poses, every speech shape, ear-bone rotations about the avatar's
     own axes (25/40/60 deg roll, pitch, splay), ear+head and ear+speech combinations; achieved ear transforms recorded per pose; the IMPORTED skin weights read
     back (AF_POSE_WEIGHTS=1).  AFCapture renders the matched chin / ear close-ups of the same driving (-afPoseFocus head).
  2. SIMULATED (AFEarSim, Play mode): the SDK's own VRCPhysBones under a scripted root sway (side to side, yaw, forward/back, return to rest); the renderers
     baked at each phase's peak ear deflection; every frame's ear angle traced.
  Both dumps go through tools/phase/unity_mouth_motion_check.py (BVH, read-only): interior vertices outside the skin shell, motion-only verdict, ear rows,
  speech rows kept informational.

    python -m tools.phase.ear_motion_unity_check --tag z4b [--expect FAIL|PASS] [--skip-sim] [--skip-captures] [--no-republish]

The broken z4b must FAIL the motion-only verdict with covers_ear_motion True; a repaired successor must PASS it with the same coverage.  `--expect` records the
expectation beside the measurement (meets_expectation); it never changes the measurement.  Closes the current Unity preview first and republishes it after.
Evidence: <builds>/_avatar/lord-z-ship-<tag>/evidence/ear-motion/.  Nothing in the project is modified except the review scripts the captures stage installs anyway."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.phase import pose_spec  # noqa: E402
from tools.phase.ship_finish_chain import CANONICAL, capacity_preflight, close_current_unity_preview, install_review_scripts, publish_verified_preview  # noqa: E402
from tools.runtime_probe import unity_run  # noqa: E402

PRODUCT = "lord-z"
LINEAGE = "lord-z/base-v1/clothing-ready/ship"


def sha256(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def blender_exe() -> str:
    return tomllib.loads((REPO / "config" / "factory.toml").read_text(encoding="utf-8"))["blender"]["exe"]


def run_check(dump: Path, out: Path, label: str) -> dict:
    from factory.avatar import blender_lock
    cmd = [blender_exe(), "-b", "--factory-startup", "--python", str(REPO / "tools" / "phase" / "unity_mouth_motion_check.py"), "--", str(dump), str(out)]
    r = blender_lock.run_registered(cmd, label, repo_root=str(REPO), capture_output=True, text=True, cwd=str(REPO))
    (out.with_suffix(".log")).write_text((r.stdout or "") + "\n--- stderr ---\n" + (r.stderr or ""), encoding="utf-8")
    if r.returncode != 0 or not out.is_file():
        raise SystemExit("unity_mouth_motion_check failed on %s (rc %s): see %s" % (dump, r.returncode, out.with_suffix(".log")))
    return json.loads(out.read_text(encoding="utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--expect", choices=["FAIL", "PASS"])
    ap.add_argument("--skip-sim", action="store_true")
    ap.add_argument("--skip-captures", action="store_true")
    ap.add_argument("--no-republish", action="store_true")
    ap.add_argument("--checks-only", action="store_true", help="re-run only the read-only checks on the dumps an earlier run left (no Unity job, no preview change) and rewrite the summary")
    ap.add_argument("--lineage", default=LINEAGE)
    a = ap.parse_args(argv)
    if a.checks_only:
        a.skip_captures = a.no_republish = True
    avatar = "%s-ship-%s" % (PRODUCT, a.tag)
    proj = CANONICAL / "builds" / "_unity" / avatar
    rt = "Assets/LordZ/Prefabs/LordZ_Ship_%s_rt.prefab" % a.tag
    fbx = proj / "Assets" / "LordZ" / "Model" / "lord-z.fbx"
    if not (proj / rt).is_file() or not fbx.is_file():
        raise SystemExit("no runtime prefab / imported FBX for %s under %s" % (a.tag, proj))
    cand = json.loads((REPO / "avatar-projects" / PRODUCT / "ship" / ("SHIP-CANDIDATE-%s.json" % a.tag)).read_text(encoding="utf-8"))
    evid = CANONICAL / "builds" / "_avatar" / avatar / "evidence" / "ear-motion"
    evid.mkdir(parents=True, exist_ok=True)
    dump = evid / "dump-deterministic"
    sim = evid / "physbone-sim"
    poses = pose_spec.head_and_ear_poses()
    if a.checks_only:
        prev = json.loads((evid / "ear-motion-check.json").read_text(encoding="utf-8")) if (evid / "ear-motion-check.json").is_file() else {}
        if not (dump / "meta.json").is_file():
            raise SystemExit("--checks-only: no deterministic dump under %s" % dump)
        summary = dict(prev, schema="af-ear-motion-check/1", tag=a.tag, avatar_id=avatar, candidate_blend=cand["current"], candidate_sha256=cand["current_sha256"], project=str(proj), prefab=rt, imported_fbx_sha256=sha256(fbx), expect=a.expect or prev.get("expect"),
                       checks_rerun_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), steps=prev.get("steps", {}))
    else:
        pre = capacity_preflight()
        print("preflight", pre, flush=True)
        if not pre["ok"]:
            raise SystemExit("REFUSED by capacity preflight: " + pre["why"])
        closed = close_current_unity_preview(PRODUCT, "ear-motion check on %s (PoseDump + AFCapture + AFEarSim) needs the project exclusively; republished after" % a.tag, repo=REPO)
        print("closed previews:", [c.get("preview_id") if isinstance(c, dict) else c for c in closed], flush=True)
        (proj / "Assets" / "Editor").mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / "tools" / "phase" / "PoseDump.cs.txt", proj / "Assets" / "Editor" / "PoseDump.cs")
        print("review scripts:", {k: v for k, v in install_review_scripts(REPO, proj).items() if v != "unchanged"}, flush=True)
    ident = {"avatar_id": avatar, "candidate_sha256": cand["current_sha256"]}
    if not a.checks_only:
        summary = {"schema": "af-ear-motion-check/1", "tag": a.tag, "avatar_id": avatar, "candidate_blend": cand["current"], "candidate_sha256": cand["current_sha256"], "project": str(proj), "prefab": rt,
                   "imported_fbx_sha256": sha256(fbx), "expect": a.expect, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "steps": {}}

        # 1. deterministic: PoseDump with the head + ear spec and the imported weights read back
        spec = evid / "pose-spec.json"
        spec.write_text(json.dumps({"poses": poses}, indent=1), encoding="utf-8", newline="\n")
        env = dict(os.environ, AF_POSE_SPEC=str(spec), AF_POSE_OUT=str(dump), AF_POSE_PREFAB=rt, AF_POSE_SHAPES=pose_spec.shapes_env(poses), AF_POSE_WEIGHTS="1", UNITY_BATCH="1", AF_AVATAR_ID=avatar, AF_OPERATION="ear-motion-posedump")
        r = unity_run.run_project_job(proj, "PoseDump.Run", evid / "posedump.log", [], batch=True, timeout=1800, env=env, candidate=fbx, outputs=[dump / "meta.json"], identity=dict(ident, operation="ear-motion-posedump"))
        summary["steps"]["posedump"] = {"status": r.get("status"), "cause": r.get("cause"), "errors": (r.get("errors") or [])[:3]}
        print("POSEDUMP", r.get("status"), r.get("cause"), flush=True)
        if r.get("status") != "COMPLETED":
            raise SystemExit("PoseDump did not complete: %s %s" % (r.get("cause"), (r.get("errors") or [])[:3]))

    # 2. the matched close-ups of the same driving (rest, three head poses, every ear entry)
    if not a.skip_captures:
        keep = {"rest", "head_turn_L", "turn_tilt_down_L", "nod_down", "vis_aa"}
        sub = [p for p in poses if p["name"] in keep or p.get("bones")]
        spec2 = evid / "capture-spec.json"
        spec2.write_text(json.dumps({"poses": sub}, indent=1), encoding="utf-8", newline="\n")
        cap = evid / "afcapture"
        r2 = unity_run.run_project_job(proj, "AFCapture.Run", evid / "afcapture.log", ["-afCaptureOut", str(cap), "-afPrefab", rt, "-afPoseSpec", str(spec2), "-afPoseOnly", "1", "-afPoseFocus", "head"], batch=False, timeout=1800,
                                       env=dict(os.environ, AF_AVATAR_ID=avatar, AF_OPERATION="ear-motion-capture"), candidate=fbx, outputs=[cap / "capture.json", cap / "DONE.json"], identity=dict(ident, operation="ear-motion-capture"))
        summary["steps"]["afcapture"] = {"status": r2.get("status"), "cause": r2.get("cause"), "errors": (r2.get("errors") or [])[:3], "poses": [p["name"] for p in sub]}
        print("AFCAPTURE", r2.get("status"), r2.get("cause"), flush=True)

    # 3. simulated: the SDK's PhysBones in Play mode under a root sway
    if not a.skip_sim and not a.checks_only:
        if sim.exists():
            shutil.rmtree(sim)
        r3 = unity_run.run_project_job(proj, "AFEarSim.Start", evid / "earsim.log", ["-afCaptureOut", str(sim), "-afPrefab", rt], batch=False, timeout=1800,
                                       env=dict(os.environ, AF_AVATAR_ID=avatar, AF_OPERATION="ear-motion-physbone-sim"), candidate=fbx, outputs=[sim / "DONE.json", sim / "earsim.json"], identity=dict(ident, operation="ear-motion-physbone-sim"))
        summary["steps"]["physbone_sim"] = {"status": r3.get("status"), "cause": r3.get("cause"), "errors": (r3.get("errors") or [])[:3]}
        print("AFEARSIM", r3.get("status"), r3.get("cause"), flush=True)

    # 4. the read-only check on each dump
    det = run_check(dump, evid / "check-deterministic.json", "ear-motion-check-deterministic-" + a.tag)
    summary["deterministic"] = {"verdict": det["verdict"], "driving": det["driving"], "weights_readback": det.get("weights_readback"),
                                "ear_rows": {k: {"outside": v["interior_vertices_outside"], "max_outside_mm": v["max_outside_mm"], "ears": v["ears"]} for k, v in det["ear_rows"].items()},
                                "head_rows_outside": {k: sum(r["outside"] for r in v.values()) for k, v in det["rows"].items() if k not in det["ear_rows"]}}
    simres = None
    if not a.skip_sim and (sim / "meta.json").is_file() and json.loads((sim / "meta.json").read_text(encoding="utf-8")).get("poses"):
        simchk = run_check(sim, evid / "check-physbone-sim.json", "ear-motion-check-physbone-sim-" + a.tag)
        es = json.loads((sim / "earsim.json").read_text(encoding="utf-8"))
        simres = {"verdict": simchk["verdict"], "driving": simchk["driving"], "physbone_manager": es.get("physbone_manager"), "physbone_components": es.get("physbone_components"), "physbone_components_enabled": es.get("physbone_components_enabled"),
                  "physbones": es.get("physbones"), "ears_moved": es.get("ears_moved"), "peak_ear_local_deg_any_frame": es.get("peak_ear_local_deg_any_frame"), "phases": es.get("phases"),
                  "rows": {k: {"outside": v["interior_vertices_outside"], "max_outside_mm": v["max_outside_mm"], "ears": v["ears"]} for k, v in simchk["ear_rows"].items()}, "frames_traced": len(es.get("frames") or [])}
    elif not a.skip_sim:
        simres = {"verdict": None, "why": "AFEarSim left no dump (see earsim.log / physbone-sim/ERROR.txt): the simulated half is UNMEASURED"}
    summary["physbone_simulation"] = simres
    dv = det["verdict"]
    sv = (simres or {}).get("verdict") or {}
    summary["result"] = {"deterministic_motion_only_ok": dv["motion_only_ok"], "deterministic_covers_ear_motion": dv["covers_ear_motion"], "deterministic_ear_rows_worst": dv["ear_rows_worst"],
                         "simulated_motion_only_ok": sv.get("motion_only_ok"), "simulated_covers_ear_motion": sv.get("covers_ear_motion"), "simulated_ears_moved": (simres or {}).get("ears_moved"),
                         "verdict": ("PASS" if dv["motion_only_ok"] and dv["covers_ear_motion"] and (sv.get("motion_only_ok") is not False) else "FAIL") if dv["covers_ear_motion"] else "UNMEASURED (no ear motion achieved)"}
    if a.expect:
        summary["result"]["meets_expectation"] = summary["result"]["verdict"] == a.expect
    summary["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out = evid / "ear-motion-check.json"
    out.write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(summary["result"], indent=1), flush=True)
    print("WROTE", out, flush=True)
    if not a.no_republish:
        try:
            pub = publish_verified_preview(PRODUCT, a.lineage, a.tag, repo=REPO)
            print("republished preview:", (pub or {}).get("preview_id") if isinstance(pub, dict) else pub, flush=True)
        except Exception as e:  # the check's evidence stands; a preview that failed to reopen is reported, never hidden
            print("preview republish FAILED:", e, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
