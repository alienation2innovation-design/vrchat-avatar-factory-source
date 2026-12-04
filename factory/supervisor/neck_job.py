"""Detached Supervisor job for the neck-shoulders region (rev 1 order R4): the region implementation behind `region_job.dispatch("neck-shoulders")`.

The shape is the torso job's: `state.json` + `journal.jsonl`, one step at a time, the first failure stops the run with the reason on disk, nothing freezes, approves, promotes or queues.

  preflight -> build (leased, gated: host construction, then the ONE Blender writer with region = neck-shoulders) -> export (the DELIVERED .blend dumped read-only) -> board (two rows + silhouette strip, hashed)
  -> prescreen (vision model on the geometry row; judge-b through the grok adapter) -> gates (the neck-shoulders region profile on the DELIVERED mesh) -> manifest

Only `--diagnostic` can complete today: a production run needs the torso to be a frozen, Gary-approved pin (whole-body directive G-E), which the writer gate enforces.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
BUILDS = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/neck-shoulders")
JOBS = BUILDS / "jobs"
EVIDENCE = REPO / "docs/r14/evidence/base-v1/candidate5/neck-shoulders"
STEPS = ("preflight", "build", "export", "board", "prescreen", "gates", "manifest")
PRESCREEN_KEYS = ["full_front", "full_back", "close_neck_front", "close_neck_back", "close_shoulder_left", "close_shoulder_right", "close_head_ring", "close_girdle_front", "close_back_spine"]


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Job:
    def __init__(self, it):
        self.it = it
        self.dir = JOBS / it
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_p = self.dir / "state.json"
        self.state = json.loads(self.state_p.read_text("utf-8")) if self.state_p.is_file() else {"iteration": it, "status": "NEW", "steps": {}, "created": utc()}

    @property
    def diagnostic(self):
        return bool(self.state.get("diagnostic"))

    def journal(self, event, **kw):
        with open(self.dir / "journal.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"at": utc(), "pid": os.getpid(), "event": event, **kw}, default=str) + "\n")

    def save(self):
        self.state_p.write_text(json.dumps(self.state, indent=1, default=str), "utf-8")

    def done(self, step):
        return self.state["steps"].get(step, {}).get("status") == "DONE"

    def result(self, step):
        return self.state["steps"].get(step, {}).get("result", {})


def evidence_dir(job):
    return EVIDENCE / ("diagnostic" if job.diagnostic else "candidates") / job.it


def step_preflight(job, a):
    import shutil
    from factory import source_authority
    authority = source_authority.resolve("lord-z", repo_root=REPO)
    free = shutil.disk_usage("C:/").free / 1e9
    if free < 20:
        raise RuntimeError(f"free disk {free:.1f} GB < 20 GB floor")
    out = BUILDS / f"lord-z-neck-shoulders-{job.it}.blend"
    if out.exists():
        raise RuntimeError(f"{out} exists and a kept build is never overwritten: choose a new iteration")
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return {"source_authority": authority, "head": head, "free_gb": round(free, 1), "blend": str(out), "job_pid": os.getpid()}


def _why(log_path):
    """The reason a build failed, from its log: the launch gate's refusal, a writer failure reason or a Blender traceback, never a bare None."""
    try:
        text = Path(log_path).read_text("utf-8", "replace")
    except OSError:
        return "no build log"
    for key in ("LAUNCH REFUSED", "refused", "failure_reason", "Traceback", "SyntaxError", "Error"):
        i = text.find(key)
        if i >= 0:
            return " ".join(text[max(0, i - 40): i + 600].split())
    return " ".join(text[-600:].split())


def step_build(job, a):
    from factory.supervisor.lease import WriterLease, transaction_env
    from tools.af import runner
    pre = job.result("preflight")
    blend = Path(pre["blend"])
    with WriterLease(REPO, holder=f"neck-job:{job.it}"):
        cmd = [sys.executable, "tools/base_v1_neck_shoulders_build.py", "--iteration", job.it, "--scratch", str(job.dir / "build"), "--evidence-dir", str(evidence_dir(job) / "host-plan"), "--out-dir", str(BUILDS)]
        if job.diagnostic:
            cmd.append("--diagnostic")
        record = runner.run(cmd, repo_root=REPO, log_path=job.dir / "build.log", cwd=REPO, env=transaction_env(), label=f"neck-job-{job.it}-build",
                            expect_output=[str(blend), str(blend) + ".report.json"], timeout=3000)
    runner.write_record(record, job.dir / "build.record.json")
    if record["outcome"] != "PASSED":
        raise RuntimeError(f"build {record['outcome']}: {record.get('outcome_why') or _why(job.dir / 'build.log')}")
    rep = json.loads(Path(str(blend) + ".report.json").read_text("utf-8"))
    if sha(blend) != rep["output_sha256"]:
        raise RuntimeError("the delivered blend does not match the sha256 its writer reported")
    scratch = job.dir / "build"
    plan_npz = scratch / f"plan-{job.it}.npz"
    if rep.get("plan_sha256") != sha(plan_npz):
        raise RuntimeError("the writer's plan sha256 is not the plan the host gated (M10)")
    out = {"blend": str(blend), "blend_sha256": rep["output_sha256"], "writer_report": rep, "record": str(job.dir / "build.record.json"), "leased_by": f"neck-job:{job.it}",
           "plan": str(plan_npz), "plan_sha256": rep["plan_sha256"], "receipt": str(scratch / f"derivation-receipt-{job.it}.json"), "source_region": str(scratch / f"source-region-{job.it}.npz"),
           "label": "DIAGNOSTIC" if job.diagnostic else "CANDIDATE"}
    if job.diagnostic:
        from factory.components import diagnostic
        diagnostic.register(REPO, rep["output_sha256"], candidate_path=str(blend), iteration=job.it, reason="neck-shoulders built with --diagnostic; frozen gates govern promotion only")
        out["diagnostic_registry"] = diagnostic.REGISTRY_REL
    return out


def step_export(job, a):
    from factory.avatar import torso_board
    blend = job.result("build")["blend"]
    out = job.dir / "delivered.npz"
    torso_board.render(REPO, "export", {"blend": blend, "out": str(out)}, job.dir / "progress", job.dir / "export.log", script="blender_scripts/qa/base_v1_torso_export.py")
    if not out.is_file():
        raise RuntimeError("the delivered mesh export wrote nothing")
    return {"npz": str(out), "sha256": sha(out), "from_blend_sha256": sha(job.result("build")["blend"])}


def _shoulder_view(params, side):
    """Camera for a shoulder ring: looking along its (arm-axis) plane normal at the ring's centroid; left is the +x side."""
    planes = params["shoulder_planes"]["rows"] if isinstance(params["shoulder_planes"], dict) else None
    row = planes[side]
    c, n = np.asarray(row["plane_centre"], float), np.asarray(row["plane_normal_axis"], float)
    return [(c + 4.0 * n).tolist(), c.tolist(), 0.34]


def _views(job):
    from factory.avatar import neck_launch, torso_board as TB
    params = json.loads((REPO / neck_launch.PARAMETERS_REL).read_text("utf-8"))["parameters"]
    c, n = np.asarray(params["head_plane"]["centre"], float), np.asarray(params["head_plane"]["normal"], float)
    zc, full = 1.40, [0, 0.03, 1.40]
    v = TB.v
    return [v("full_front", [0, -6, zc], full, 0.62), v("full_back", [0, 6, zc], full, 0.62), v("side_left", [-6, 0.03, zc], full, 0.62),
            v("q34_left", [-3.5, -3.5, zc], full, 0.62), v("q34_right", [3.5, -3.5, zc], full, 0.62),
            v("close_neck_front", [0, -6, 1.47], [0, 0.03, 1.47], 0.32), v("close_neck_back", [0, 6, 1.47], [0, 0.03, 1.47], 0.32),
            v("close_head_ring", (c + 6.0 * n).tolist(), c.tolist(), 0.24),
            v("close_shoulder_left", *_shoulder_view(params, "shoulder-left")), v("close_shoulder_right", *_shoulder_view(params, "shoulder-right")),
            v("close_girdle_front", [0, -6, 1.27], [0, 0, 1.27], 0.46), v("close_girdle_back", [0, 6, 1.27], [0, 0, 1.27], 0.46),
            v("close_back_spine", [0, 6, 1.38], [0, 0.05, 1.38], 0.26)]


def step_board(job, a):
    """The matched board comes before any numeric gate of the delivered candidate: source row from the extracted region, candidate row from the DELIVERED .blend, same cameras and lights."""
    from factory.avatar import torso_board as TB
    from tools import ns_diagnostic_build as D
    views = _views(job)
    work = job.dir / "board_work"
    TB.render_rows(REPO, work, job.result("build")["source_region"], job.result("build")["blend"], views, modes=("source", "cand_geo"))
    out_dir = evidence_dir(job) / "board"
    files = TB.compose(work, views, out_dir, f"neck-shoulders {job.it}" + (" (DIAGNOSTIC)" if job.diagnostic else ""))
    manifest = {"candidate": f"neck-shoulders {job.it}", "status": "DIAGNOSTIC_NOT_PROMOTABLE" if job.diagnostic else "PENDING_GARY_VISUAL_APPROVAL", "views": views, "files": files, "rows": [r for r, _ in TB.ROWS],
                "what_you_are_looking_at": D.legend(), "candidate_sha256": job.result("build")["blend_sha256"], "source_region_sha256": sha(job.result("build")["source_region"])}
    (out_dir / "board.json").write_text(json.dumps(manifest, indent=1), "utf-8")
    if len([k for k, v in files.items() if v["row"] == "panel"]) != len(views) or "BOARD.png" not in files:
        raise RuntimeError("board incomplete")
    return {"dir": str(out_dir), "views": len(views), "files": len(files), "manifest": str(out_dir / "board.json"), "manifest_sha256": sha(out_dir / "board.json")}


def step_prescreen(job, a):
    from tools import ns_diagnostic_build as D
    res = D.prescreen(job.result("board")["dir"], PRESCREEN_KEYS, job.dir)
    (evidence_dir(job) / "prescreen.json").write_text(json.dumps(res, indent=1), "utf-8")
    if res["verdict"] == "PRESCREEN_UNAVAILABLE":
        raise RuntimeError("prescreen unavailable: a PRESCREEN_UNAVAILABLE is a stop, not a pass")
    return res


def step_gates(job, a):
    import numpy as np
    from factory.avatar import neck_launch, neck_region as N, region_gates
    z = np.load(job.result("export")["npz"])
    Vd, Fd = z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64)
    s = np.load(job.result("build")["source_region"])
    params = json.loads((REPO / neck_launch.PARAMETERS_REL).read_text("utf-8"))["parameters"]
    pin = params["input_ring_pin"]
    ring, _ = N.input_ring_from_export(pin["export_path"], plane_z=float(params["upper_girdle_z_m"]))
    m = N.neck_metrics(Vd, Fd, s["V"].astype(float), s["F"].reshape(-1, 3).astype(np.int64), allocation_window=params["allocation"]["window"], input_ring_points=ring, feature_rows=True)
    problems = region_gates.problems("neck-shoulders", m)
    spine = N.groove_deviation(Vd, Fd, s["V"].astype(float), s["F"].reshape(-1, 3).astype(np.int64))
    m["spine_groove"] = spine                    # a finding, not a gate row (overnight order A3.3): more than 0.5 mm is build-introduced
    (job.dir / "metrics-delivered.json").write_text(json.dumps({"metrics": m, "problems": problems}, indent=1, default=float), "utf-8")
    plan = np.load(job.result("build")["plan"])
    dv = float(np.abs(plan["V"][: len(Vd)].astype(np.float64) - Vd).max()) if len(plan["V"]) == len(Vd) else None
    if dv is None or dv > 1e-6:
        raise RuntimeError(f"the delivered mesh is not the planned mesh (max |dV| {dv})")
    return {"metrics_file": str(job.dir / "metrics-delivered.json"), "problems": problems, "delivered_vs_plan_max_dv_m": dv,
            "input_pin": {"candidate_sha256": pin["candidate_sha256"], "ring_sha256": pin["ring_sha256"]}}


def step_manifest(job, a):
    """The candidate manifest: one file naming the exact bytes, the plan, the pin, the gate result and the board."""
    b, g, p = job.result("build"), job.result("gates"), job.result("prescreen")
    ed = evidence_dir(job)
    ed.mkdir(parents=True, exist_ok=True)
    (ed / "writer-report.json").write_text(json.dumps(b["writer_report"], indent=1), "utf-8")
    run = {"iteration": job.it, "status": "DIAGNOSTIC_NOT_PROMOTABLE" if job.diagnostic else "PENDING_GARY_VISUAL_APPROVAL", "steps": {k: v["status"] for k, v in job.state["steps"].items()}, "journal": str(job.dir / "journal.jsonl")}
    (ed / "run-report.json").write_text(json.dumps(run, indent=1), "utf-8")
    man = {"schema": "af-neck-shoulders-candidate-manifest/1", "component": "neck-shoulders", "iteration": job.it, "label": b["label"], "candidate": {"path": b["blend"], "sha256": b["blend_sha256"]},
           "plan_sha256": b["plan_sha256"], "receipt": b["receipt"], "input_pin": g["input_pin"], "gate_problems": g["problems"], "prescreen": {"verdict": p["verdict"], "judge_state": p["judge_state"]},
           "board": job.result("board")["manifest"], "queued": False, "promotable": False if job.diagnostic else None,
           "not": "No Gary verdict exists. This manifest is not an approval, a freeze or a promotion."}
    (ed / "manifest.json").write_text(json.dumps(man, indent=1), "utf-8")
    return {"manifest": str(ed / "manifest.json"), "manifest_sha256": sha(ed / "manifest.json")}


RUNNERS = {"preflight": step_preflight, "build": step_build, "export": step_export, "board": step_board, "prescreen": step_prescreen, "gates": step_gates, "manifest": step_manifest}


def run(a):
    job = Job(a.iteration)
    if not job.state["steps"]:
        job.state["diagnostic"] = bool(a.diagnostic)
    job.state["status"] = "RUNNING"
    job.state["pid"] = os.getpid()
    job.save()
    job.journal("job_started", resumed=bool(job.state["steps"]))
    for step in STEPS:
        if job.done(step):
            continue
        job.journal("step_started", step=step)
        job.state["steps"][step] = {"status": "RUNNING", "started": utc()}
        job.save()
        try:
            res = RUNNERS[step](job, a)
        except Exception as exc:                                    # noqa: BLE001
            job.state["steps"][step] = {"status": "FAILED", "at": utc(), "error": f"{type(exc).__name__}: {exc}"[:2000]}
            job.state["status"] = "FAILED"
            job.save()
            job.journal("step_failed", step=step, error=str(exc)[:2000])
            return 1
        job.state["steps"][step] = {"status": "DONE", "at": utc(), "result": res}
        job.save()
        job.journal("step_done", step=step)
    job.state["status"] = "DIAGNOSTIC_COMPLETE" if job.diagnostic else "NEEDS_GARY_AND_FROZEN_TORSO"
    job.save()
    job.journal("job_finished", status=job.state["status"])
    return 0


def start(a):
    jd = JOBS / a.iteration
    jd.mkdir(parents=True, exist_ok=True)
    log = open(jd / "job.log", "ab")
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    cmd = [sys.executable, "-m", "factory.supervisor.neck_job", "run", "--iteration", a.iteration] + (["--diagnostic"] if a.diagnostic else [])
    p = subprocess.Popen(cmd, cwd=str(REPO), stdin=subprocess.DEVNULL, stdout=log, stderr=log, creationflags=flags, close_fds=True)
    (jd / "pid.txt").write_text(str(p.pid))
    print(json.dumps({"started": True, "iteration": a.iteration, "pid": p.pid, "state": str(jd / "state.json"), "journal": str(jd / "journal.jsonl"), "log": str(jd / "job.log")}))
    return 0


def status(a):
    p = JOBS / a.iteration / "state.json"
    if not p.is_file():
        print(json.dumps({"status": "NO_SUCH_JOB"}))
        return 1
    s = json.loads(p.read_text("utf-8"))
    print(json.dumps({"status": s["status"], "steps": {k: v["status"] for k, v in s["steps"].items()}, "failed": {k: v.get("error") for k, v in s["steps"].items() if v["status"] == "FAILED"}}, indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("start", "run", "status"))
    ap.add_argument("--iteration", required=True)
    ap.add_argument("--diagnostic", action="store_true")
    a = ap.parse_args(argv)
    return {"start": start, "run": run, "status": status}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
