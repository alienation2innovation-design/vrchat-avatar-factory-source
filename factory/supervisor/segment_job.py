"""Detached Supervisor job for a Part B base-body region (overnight order): the region implementation behind `region_job.dispatch(<region>)`, same shape as `neck_job` and the torso job.

    python -m factory.supervisor.segment_job start --region upper-arms-elbows --iteration v1-upper-arms-elbows1 --diagnostic [--upstream '{"upper-arms-elbows": "v1-..."}']

  preflight -> build (leased, gated: host construction, then the ONE Blender writer with the region parameter) -> export -> board (two rows + silhouette strip) -> prescreen -> gates -> manifest

Diagnostic only: a pinned neighbour that is not an approved candidate can never become a production run (writer_gate refuses it).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
PRESCREEN_STORE = REPO / "docs/r14/evidence/base-v1/candidate5/prescreen-panels.json"        # per-panel verdicts keyed by render sha (factory.avatar.prescreen_rule)
STEPS = ("preflight", "build", "export", "board", "prescreen", "gates", "manifest")


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Job:
    def __init__(self, region, it):
        from factory.avatar import region_defs as RD
        self.region, self.it = region, it
        self.dir = RD.job_dir(region, it)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_p = self.dir / "state.json"
        self.state = json.loads(self.state_p.read_text("utf-8")) if self.state_p.is_file() else {"iteration": it, "region": region, "status": "NEW", "steps": {}, "created": utc()}

    @property
    def diagnostic(self):
        return bool(self.state.get("diagnostic"))

    @property
    def upstream(self):
        return self.state.get("upstream") or {}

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
    from factory.avatar import region_defs as RD
    return RD.evidence_dir(job.region, job.it, diagnostic=job.diagnostic)


def _why(log_path):
    try:
        text = Path(log_path).read_text("utf-8", "replace")
    except OSError:
        return "no build log"
    for key in ("LAUNCH REFUSED", "REFUSED", "refused", "failure_reason", "Traceback", "SyntaxError", "Error"):
        i = text.find(key)
        if i >= 0:
            return " ".join(text[max(0, i - 40): i + 700].split())
    return " ".join(text[-600:].split())


def step_preflight(job, a):
    from factory import source_authority
    from factory.avatar import region_defs as RD
    authority = source_authority.resolve("lord-z", repo_root=REPO)
    free = shutil.disk_usage("C:/").free / 1e9
    if free < 20:
        raise RuntimeError(f"free disk {free:.1f} GB < 20 GB floor")
    out = RD.BUILDS / job.region / f"lord-z-{job.region}-{job.it}.blend"
    if out.exists():
        raise RuntimeError(f"{out} exists and a kept build is never overwritten: choose a new iteration")
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return {"source_authority": authority, "head": head, "free_gb": round(free, 1), "blend": str(out), "job_pid": os.getpid()}


def step_build(job, a):
    from factory.avatar import region_defs as RD
    from factory.supervisor.lease import WriterLease, transaction_env
    from tools.af import runner
    pre = job.result("preflight")
    blend = Path(pre["blend"])
    with WriterLease(REPO, holder=f"{job.region}-job:{job.it}"):
        cmd = [sys.executable, "tools/base_v1_segment_build.py", "--region", job.region, "--iteration", job.it, "--scratch", str(job.dir / "build"), "--evidence-dir", str(evidence_dir(job) / "host-plan"),
               "--out-dir", str(RD.BUILDS / job.region), "--upstream", json.dumps(job.upstream)]
        if job.diagnostic:
            cmd.append("--diagnostic")
        record = runner.run(cmd, repo_root=REPO, log_path=job.dir / "build.log", cwd=REPO, env=transaction_env(), label=f"{job.region}-job-{job.it}-build",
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
    out = {"blend": str(blend), "blend_sha256": rep["output_sha256"], "writer_report": rep, "record": str(job.dir / "build.record.json"), "leased_by": f"{job.region}-job:{job.it}", "plan": str(plan_npz),
           "plan_sha256": rep["plan_sha256"], "receipt": str(scratch / f"derivation-receipt-{job.it}.json"), "source_region": str(scratch / f"source-region-{job.it}.npz"), "label": "DIAGNOSTIC" if job.diagnostic else "CANDIDATE"}
    if job.diagnostic:
        from factory.components import diagnostic
        diagnostic.register(REPO, rep["output_sha256"], candidate_path=str(blend), iteration=job.it, reason=f"{job.region} built with --diagnostic; frozen gates govern promotion only")
    return out


def step_export(job, a):
    from factory.avatar import torso_board
    blend = job.result("build")["blend"]
    out = job.dir / "delivered.npz"
    torso_board.render(REPO, "export", {"blend": blend, "out": str(out)}, job.dir / "progress", job.dir / "export.log", script="blender_scripts/qa/base_v1_torso_export.py")
    if not out.is_file():
        raise RuntimeError("the delivered mesh export wrote nothing")
    return {"npz": str(out), "sha256": sha(out), "from_blend_sha256": sha(job.result("build")["blend"])}


def _params(job):
    from factory.avatar import region_launch
    return json.loads((REPO / region_launch.parameters_rel(job.region)).read_text("utf-8"))["parameters"]


def views_for(job):
    """Matched cameras: per side (or the whole region) a front, a back and a side view framed on that piece's own bounding box, and one close-up per declared ring looking along its plane normal at its centre."""
    from factory.avatar import torso_board as TB
    params = _params(job)
    rp = params["ring_planes"]
    src = np.load(job.result("build")["source_region"])["V"].astype(float)
    groups = {"left": src[src[:, 0] > 0], "right": src[src[:, 0] < 0]} if any(k.endswith(("-left", "-right")) for k in rp) else {"all": src}
    v = TB.v
    views = []
    for g, pts in groups.items():
        if len(pts) == 0:
            continue
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        cen = ((lo + hi) / 2).tolist()
        ext = float((hi - lo).max())
        ortho = round(ext * 1.25 + 0.04, 3)
        tag = "" if g == "all" else f"{g}_"
        views += [v(f"{tag}front", [cen[0], -6, cen[2]], cen, ortho), v(f"{tag}back", [cen[0], 6, cen[2]], cen, ortho), v(f"{tag}side", [(-6 if g != "left" else 6), cen[1], cen[2]], cen, ortho)]
    for nm, r in rp.items():
        c, n = np.asarray(r["centre"], float), np.asarray(r["normal_outward"], float)
        views.append(v(f"close_{nm}", (c + 4.0 * n).tolist(), c.tolist(), 0.28))
    return views


def legend(job):
    params = _params(job)
    names = list(params["ring_planes"])
    pinned = [k for k, r in params["ring_planes"].items() if r.get("pinned")]
    return [
        "DIAGNOSTIC BUILD. This is the " + job.region + " region only, built on the host from the exact-cut source region and rendered read-only. It is evidence and a visual check of the construction, not a candidate: it is not queued, promoted or published.",
        "Top row: the approved Meshy source surface of this region. Second row: the delivered candidate geometry. Cameras and lighting match across rows. There is no baked-normal row: the normal map is baked once, at assembly.",
        "DECLARED OPEN RINGS (expected to look like cut edges, not defects): " + ", ".join(names) + ". Pinned rings (" + ", ".join(pinned) + ") are the neighbour's ring vertex for vertex and belong to that neighbour; "
        "the others are this region's, each cut by a plane perpendicular to the local limb axis fitted on the source's cross-sections.",
        "Under the rows, the silhouette strip is red where the candidate has geometry the source row does not, or the reverse. It means something only where both rows define the same region.",
        "Deliberately missing: every other region, clothing and accessories. A region pinned to a diagnostic neighbour is itself diagnostic.",
    ]


def step_board(job, a):
    from factory.avatar import torso_board as TB
    views = views_for(job)
    work = job.dir / "board_work"
    TB.render_rows(REPO, work, job.result("build")["source_region"], job.result("build")["blend"], views, modes=("source", "cand_geo"))
    out_dir = evidence_dir(job) / "board"
    files = TB.compose(work, views, out_dir, f"{job.region} {job.it}" + (" (DIAGNOSTIC)" if job.diagnostic else ""))
    manifest = {"candidate": f"{job.region} {job.it}", "status": "DIAGNOSTIC_NOT_PROMOTABLE" if job.diagnostic else "PENDING_GARY_VISUAL_APPROVAL", "views": views, "files": files, "rows": [r for r, _ in TB.ROWS],
                "what_you_are_looking_at": legend(job), "candidate_sha256": job.result("build")["blend_sha256"], "source_region_sha256": sha(job.result("build")["source_region"])}
    (out_dir / "board.json").write_text(json.dumps(manifest, indent=1), "utf-8")
    if len([k for k, v in files.items() if v["row"] == "panel"]) != len(views) or "BOARD.png" not in files:
        raise RuntimeError("board incomplete")
    return {"dir": str(out_dir), "views": len(views), "files": len(files), "manifest": str(out_dir / "board.json"), "manifest_sha256": sha(out_dir / "board.json"), "view_names": [x["name"] for x in views]}


def _reference_panels(job, board_dir):
    """Meshy-images order R1/R4: the same board is also judged against the approved Meshy design images (generic: the binding map, not this region).  Advisory except an ANATOMY mismatch; a failure to run is recorded, never a pass."""
    try:
        from factory.avatar import reference_panel as RP
        res = RP.run(board_dir, candidate=f"{job.region}:{job.it}", store_path=REPO / "docs/r14/evidence/base-v1/candidate5/reference-panels.json", cwd=job.dir)
        return {"verdict": res["verdict"], "blocking_anatomy": res["blocking_anatomy"], "advisory_fails": res["advisory_fails"], "panels": {k: v["verdict"] for k, v in res["panels"].items()}}
    except Exception as exc:                                              # noqa: BLE001
        return {"verdict": "UNAVAILABLE", "error": f"{type(exc).__name__}: {exc}"[:300]}


def prescreen(job, board_dir, keys):
    from factory.avatar import automated_judge
    params = _params(job)
    names = list(params["ring_planes"])
    prompt = (f"You are a strict visual QA prescreen for the GEOMETRY of a clean nude 3D avatar body region: {job.region} (DIAGNOSTIC build). Each image (use the Read tool on every file) is a view panel with TWO identical-camera "
              "rows from top to bottom: SOURCE clay of the exact extracted source surface of this region, CANDIDATE clay (geometry only), then a silhouette-difference strip. There is no baked normal map on this board: it is baked once, "
              f"later, over the whole assembled body, so do not judge or mention normal-map detail. THESE EDGES ARE DECLARED OPEN RINGS (interfaces with neighbouring regions) and must not be failed for being open or for looking like cut edges: {', '.join(names)}. "
              "Judge the CANDIDATE row against the source row between those rings: is the anatomy preserved, with no torn or creased bands, hard rectangular steps, folds, spikes or crumpled geometry, and nothing flattened or missing? "
              "A visible crease, tear, step, spike or fold in the surface is a FAIL; softness alone is a note. Files:\n" + "\n".join(str(Path(board_dir) / f"{k}.png") for k in keys) +
              "\nAnswer with at most 8 lines of reasons, then a FINAL line that is exactly `PRESCREEN_PASS` or `PRESCREEN_FAIL`.")
    files = [str(Path(board_dir) / f"{k}.png") for k in keys]
    log = job.dir / "prescreen.log"
    from factory.avatar import prescreen_rule as PR
    store_p = PRESCREEN_STORE
    store = PR.load_store(store_p)
    panels = {k: {"render": Path(board_dir) / "rows" / f"{k}__cand_geo.png", "image": Path(board_dir) / f"{k}.png"} for k in keys}
    header = prompt.rsplit("Answer with at most 8 lines", 1)[0].split("Files:")[0]
    rule = PR.apply_rule(panels, store, PR.claude_panel_judge(header, {k: str(v["image"]) for k, v in panels.items()}, cwd=job.dir, add_dir=board_dir), candidate=f"{job.region}:{job.it}")
    PR.save_store(store_p, store)
    cli = shutil.which("claude")
    code = 0 if cli else None
    verdict = rule["verdict"]
    text = json.dumps({"rule": "factory.avatar.prescreen_rule (Part D D0)", "changed": rule["changed"], "inherited": rule["inherited"], "blocking": rule["blocking"], "judge_noise": rule["judge_noise"],
                       "panels": rule["panels"]}, indent=1, default=str)
    log.write_text(text, "utf-8")
    first = {"judge": f"{job.region}-prescreen", "family": "anthropic", "verdict": verdict, "verdict_source": "claude-cli"}
    from factory.avatar.judges import grok
    second = grok.judge(prompt, files)
    ref = _reference_panels(job, board_dir)
    return {"verdict": verdict, "reasons": text.strip()[-1800:], "log": str(log), "log_sha256": sha(log), "images": keys, "rule": {k: rule[k] for k in ("changed", "inherited", "blocking", "judge_noise")}, "cli_exit_code": code, "cli_found": bool(cli), "judges": [first, second],
            "judge_state": automated_judge.aggregate([first, second]), "reference_panels": ref, "note": "A vision-model prescreen never satisfies the visual gate; it runs on the geometry-only row against the source row."}


def step_prescreen(job, a):
    names = job.result("board")["view_names"]
    keys = [k for k in names if k.endswith(("front", "back")) or k.startswith("close_")][:10]
    res = prescreen(job, job.result("board")["dir"], keys)
    (evidence_dir(job) / "prescreen.json").write_text(json.dumps(res, indent=1), "utf-8")
    if res["verdict"] == "PRESCREEN_UNAVAILABLE":
        raise RuntimeError("prescreen unavailable: a PRESCREEN_UNAVAILABLE is a stop, not a pass")
    return res


def step_gates(job, a):
    from factory.avatar import neck_region as N, region_gates, region_pins as P, segment_region as S
    z = np.load(job.result("export")["npz"])
    Vd, Fd = z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64)
    s = np.load(job.result("build")["source_region"])
    params = _params(job)
    rp = params["ring_planes"]
    classify = S.make_classifier({k: r["centre"] for k, r in rp.items()})
    pins = {p["name"]: P.pin_points(p) for p in params["input_pins"]}
    m = N.neck_metrics(Vd, Fd, s["V"].astype(float), s["F"].reshape(-1, 3).astype(np.int64), allocation_window=params["allocation"]["window"], classify=classify, declared=list(rp), pins=pins, feature_rows=True, pin_offsets={p["name"]: p["first_row_offset_m"] for p in params["input_pins"] if p.get("first_row_offset_m")})
    problems = region_gates.problems(job.region, m)
    (job.dir / "metrics-delivered.json").write_text(json.dumps({"metrics": m, "problems": problems}, indent=1, default=float), "utf-8")
    plan = np.load(job.result("build")["plan"])
    dv = float(np.abs(plan["V"][: len(Vd)].astype(np.float64) - Vd).max()) if len(plan["V"]) == len(Vd) else None
    if dv is None or dv > 1e-6:
        raise RuntimeError(f"the delivered mesh is not the planned mesh (max |dV| {dv})")
    return {"metrics_file": str(job.dir / "metrics-delivered.json"), "problems": problems, "delivered_vs_plan_max_dv_m": dv, "input_pins": [{"name": p["name"], "candidate_sha256": p["candidate_sha256"], "ring_sha256": p["ring_sha256"]} for p in params["input_pins"]]}


def step_manifest(job, a):
    b, g, p = job.result("build"), job.result("gates"), job.result("prescreen")
    ed = evidence_dir(job)
    ed.mkdir(parents=True, exist_ok=True)
    (ed / "writer-report.json").write_text(json.dumps(b["writer_report"], indent=1), "utf-8")
    run = {"iteration": job.it, "region": job.region, "status": "DIAGNOSTIC_NOT_PROMOTABLE" if job.diagnostic else "PENDING_GARY_VISUAL_APPROVAL", "steps": {k: v["status"] for k, v in job.state["steps"].items()}, "journal": str(job.dir / "journal.jsonl")}
    (ed / "run-report.json").write_text(json.dumps(run, indent=1), "utf-8")
    man = {"schema": "af-region-candidate-manifest/1", "component": job.region, "iteration": job.it, "label": b["label"], "candidate": {"path": b["blend"], "sha256": b["blend_sha256"]}, "plan_sha256": b["plan_sha256"],
           "receipt": b["receipt"], "input_pins": g["input_pins"], "gate_problems": g["problems"], "prescreen": {"verdict": p["verdict"], "judge_state": p["judge_state"]}, "board": job.result("board")["manifest"],
           "queued": False, "promotable": False if job.diagnostic else None, "diagnostic_pinned_to_diagnostic_neighbours": job.diagnostic, "not": "No Gary verdict exists. This manifest is not an approval, a freeze or a promotion."}
    (ed / "manifest.json").write_text(json.dumps(man, indent=1), "utf-8")
    return {"manifest": str(ed / "manifest.json"), "manifest_sha256": sha(ed / "manifest.json")}


RUNNERS = {"preflight": step_preflight, "build": step_build, "export": step_export, "board": step_board, "prescreen": step_prescreen, "gates": step_gates, "manifest": step_manifest}


def run(a):
    job = Job(a.region, a.iteration)
    if not job.state["steps"]:
        job.state["diagnostic"] = bool(a.diagnostic)
        job.state["upstream"] = json.loads(a.upstream)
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
    job.state["status"] = "DIAGNOSTIC_COMPLETE" if job.diagnostic else "NEEDS_GARY_AND_FROZEN_NEIGHBOURS"
    job.save()
    job.journal("job_finished", status=job.state["status"])
    return 0


def start(a):
    from factory.avatar import region_defs as RD
    jd = RD.job_dir(a.region, a.iteration)
    jd.mkdir(parents=True, exist_ok=True)
    log = open(jd / "job.log", "ab")
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    cmd = [sys.executable, "-m", "factory.supervisor.segment_job", "run", "--region", a.region, "--iteration", a.iteration, "--upstream", a.upstream] + (["--diagnostic"] if a.diagnostic else [])
    p = subprocess.Popen(cmd, cwd=str(REPO), stdin=subprocess.DEVNULL, stdout=log, stderr=log, creationflags=flags, close_fds=True)
    (jd / "pid.txt").write_text(str(p.pid))
    print(json.dumps({"started": True, "region": a.region, "iteration": a.iteration, "pid": p.pid, "journal": str(jd / "journal.jsonl")}))
    return 0


def status(a):
    from factory.avatar import region_defs as RD
    p = RD.job_dir(a.region, a.iteration) / "state.json"
    if not p.is_file():
        print(json.dumps({"status": "NO_SUCH_JOB"}))
        return 1
    s = json.loads(p.read_text("utf-8"))
    print(json.dumps({"status": s["status"], "steps": {k: v["status"] for k, v in s["steps"].items()}, "failed": {k: v.get("error") for k, v in s["steps"].items() if v["status"] == "FAILED"}}, indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("start", "run", "status"))
    ap.add_argument("--region", required=True)
    ap.add_argument("--iteration", required=True)
    ap.add_argument("--upstream", default="{}")
    ap.add_argument("--diagnostic", action="store_true")
    a = ap.parse_args(argv)
    return {"start": start, "run": run, "status": status}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
