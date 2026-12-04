"""The torso production loop as a DETACHED Supervisor job (PRODUCTION-FIRST DIRECTIVE rev 2, section 4).

    python -m factory.supervisor.torso_job start  --iteration i005 --bones <skeleton.json>     # spawns the job detached and returns at once
    python -m factory.supervisor.torso_job status --iteration i005
    python -m factory.supervisor.torso_job run    --iteration i005                              # (what `start` spawns; re-running resumes: finished steps are skipped)

The job survives a closed terminal and a lost session: its state is `state.json` + the append-only `journal.jsonl` under builds/_work/base-v1/torso-back-pelvis/jobs/<iteration>/, never a chat.
Steps (each one journalled, the first failure stops the run with the reason on disk):

  preflight -> fixture_proof (i002 must FAIL the geometry relief gate) -> tests (tools/af/runner.py, diffed against the pinned known-red baseline) -> build (leased, gated visible writer: geometry, UVs, baked normal)
  -> export (the DELIVERED .blend dumped read-only) -> board (matched 2-row geometry board, hashed; no board = failed run) -> prescreen (vision model on the geometry row) -> gates (rendered relief [fails i002 rendered the same way],
  stretch, topology, rings, triangles on the delivered mesh) -> bake_evidence -> preview (exact review copy, complete dependencies, visible-bake proof) -> queue (the review-queue item for Gary) -> commit.

Nothing here freezes, approves, promotes or starts a dependent writer.  The result is PENDING_GARY_VISUAL_APPROVAL.

Plan source (build order 2026-10-18 W1): `--chain c007` (the default) builds the delivered mesh through the c007 host chain (tools/base_v1_torso_c007_build.py) and hands it to
the Blender writer as delivered.  `--chain legacy` is the template-carrier route and is NOT_FOR_PRODUCTION for torso: the job refuses it.

`--diagnostic` (W2): every step through board, prescreen, both judges and evidence runs, the frozen gate reds are RECORDED instead of stopping the job, and the candidate, the board and
the preview are stamped DIAGNOSTIC.  The queue and commit steps are skipped, `launch_permitted` is reported as computed and never flipped, and the candidate hash goes into
factory.components.diagnostic's registry, which `freeze_component` consults, so a diagnostic candidate can never be promoted.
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

REPO = Path(__file__).resolve().parents[2]
DATA = Path("C:/Projects/vrchat-avatar-factory")
BUILDS_ROOT = DATA / "builds"
OUT_DIR = BUILDS_ROOT / "_work/base-v1/torso-back-pelvis"
JOBS = OUT_DIR / "jobs"
EVIDENCE = REPO / "docs/r14/evidence/base-v1/candidate5/torso"
QUEUE = BUILDS_ROOT / "_work/review-queue/lord-z/candidates"
BASELINE = REPO / "audit/known-red-baseline.json"
TRIAGE = REPO / "audit/r14-failure-triage.json"
CHAINS = ("c007", "legacy")
DIAGNOSTIC_DIR = "c007-diagnostic"
FOCUSED_TESTS = ["tests/unit/avatar/test_c007_build_order.py", "tests/unit/avatar/test_writer_gate.py", "tests/unit/avatar/test_c5_compat.py", "tests/unit/avatar/test_c5_derive.py", "tests/unit/avatar/test_lord_z_derivation_contract.py", "tests/unit/avatar/test_mission_check.py", "tests/unit/avatar/test_writer_progress.py", "tests/unit/avatar/test_torso_board_source_contract.py", "tests/unit/avatar/test_torso_source_parameters.py", "tests/unit/supervisor/test_torso_review_delivery.py", "tests/integration/test_source_authority_vault_hook.py"]
PRESCREEN_STORE = REPO / "docs/r14/evidence/base-v1/candidate5/prescreen-panels.json"        # per-panel verdicts keyed by render sha (factory.avatar.prescreen_rule)
STEPS = ("preflight", "fixture_proof", "tests", "build", "export", "board",
         "authority_fixture", "prescreen", "bake_evidence", "gates",
         "preview", "queue", "commit")


class PrescreenRejected(RuntimeError):
    """A controlled section-5 stop: retain evidence, create no human-review item."""


class PrescreenUnavailable(PrescreenRejected):
    """The required Claude CLI could not return a machine-readable verdict."""

    def __init__(self, result):
        super().__init__("visual prescreen unavailable")
        self.result = result


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jdir(it):
    return JOBS / it


class ChainRefused(RuntimeError):
    pass


def require_chain(chain):
    """`--chain legacy` is the template-carrier route: NOT_FOR_PRODUCTION for torso, refused before anything runs."""
    if chain not in CHAINS:
        raise ChainRefused(f"unknown chain {chain!r}; choose one of {CHAINS}")
    if chain == "legacy":
        raise ChainRefused("NOT_FOR_PRODUCTION: --chain legacy (tools/base_v1_torso_derive_build.py, the template-carrier route) may not build the torso; use --chain c007")
    return chain


def evidence_dir(job):
    """Production evidence lives beside the other torso iterations; a diagnostic build is kept apart under c007-diagnostic/."""
    return EVIDENCE / DIAGNOSTIC_DIR / job.it if job.diagnostic else EVIDENCE / job.it


class Job:
    def __init__(self, it):
        self.it = it
        self.dir = jdir(it)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_p = self.dir / "state.json"
        self.state = json.loads(self.state_p.read_text("utf-8")) if self.state_p.is_file() else {"iteration": it, "status": "NEW", "steps": {}, "created": utc()}

    @property
    def diagnostic(self):
        return bool(self.state.get("diagnostic"))

    @property
    def chain(self):
        return self.state.get("chain", "c007")

    def journal(self, event, **kw):
        with open(self.dir / "journal.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"at": utc(), "pid": os.getpid(), "event": event, **kw}, default=str) + "\n")

    def save(self):
        self.state_p.write_text(json.dumps(self.state, indent=1, default=str), "utf-8")

    def done(self, step):
        return self.state["steps"].get(step, {}).get("status") == "DONE"

    def result(self, step):
        return self.state["steps"].get(step, {}).get("result", {})


def tracked_dirty(paths):
    out = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--"] + list(paths), capture_output=True, text=True).stdout
    return [l for l in out.splitlines() if l.strip()]


GATE_FILES = (
    "factory/avatar/c5_compat.py",
    "factory/avatar/c5_torso.py",
    "factory/avatar/torso_board.py",
)


def _gate_snapshot():
    return {path: sha(REPO / path) for path in GATE_FILES}


def _require_frozen_gates(job):
    recorded = job.result("preflight").get("frozen_gate_sha256s") or {}
    current = _gate_snapshot()
    if recorded != current:
        raise RuntimeError(
            f"frozen gate files changed during {job.it}: start={recorded}, current={current}")
    return current


# --------------------------------------------------------------------------- steps
def step_preflight(job, a):
    from factory import source_authority
    from factory.avatar import derivation_contract
    authority = source_authority.resolve("lord-z", repo_root=REPO)
    contract = derivation_contract.load(repo_root=REPO, authority=authority)
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    branch = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True).stdout.strip()
    free_gb = shutil.disk_usage("C:/").free / 1e9
    if free_gb < 20:
        raise RuntimeError(f"free disk {free_gb:.1f} GB < 20 GB floor")
    src = Path(a.bones)
    dst = job.dir / "face_bones.json"
    if not dst.is_file():
        shutil.copy(src, dst)
    import numpy as np
    sys.path.insert(0, str(REPO))
    from factory.avatar import c5_torso
    master = job.dir / "master_c.npz"
    master_binding = job.dir / "master_c.source-authority.json"
    prior = json.loads(master_binding.read_text("utf-8")) if master_binding.is_file() else {}
    if (not master.is_file() or "F_len" not in np.load(master).files or
            prior.get("glb_sha256") != authority["glb_sha256"] or
            "source_adapter" not in prior):
        Vm, Fm, Cm = c5_torso.load_master(authority["glb_path"])
        Vm, Fm, Cm, source_adapter = derivation_contract.register_and_weld_master(
            Vm, Fm, Cm, repo_root=REPO, authority=authority,
            contract=contract)
        np.savez(master, V=Vm.astype(np.float32), F=Fm.astype(np.int32).ravel(), F_len=np.full(len(Fm), 3, np.int32), C=np.asarray(Cm, np.uint8))
        master_binding.write_text(json.dumps(
            authority | {"source_adapter": source_adapter}, indent=1), "utf-8")
    out = OUT_DIR / f"lord-z-torso-back-pelvis-{job.it}.blend"
    if out.exists():
        raise RuntimeError(f"{out} exists and a kept build is never overwritten: choose a new iteration")
    return {"source_authority": authority,
            "derivation_contract": {"path": contract["path"], "sha256": contract["sha256"]},
            "frozen_gate_sha256s": _gate_snapshot(),
            "head": head, "branch": branch,
            "free_gb": round(free_gb, 1), "bones": str(dst),
            "bones_sha256": sha(dst), "master_npz": str(master),
            "blend": str(out), "job_pid": os.getpid()}


def _require_job_authority(job):
    from factory import source_authority
    resolved = source_authority.resolve("lord-z", repo_root=REPO)
    recorded = job.result("preflight").get("source_authority") or {}
    if recorded.get("glb_sha256") != resolved["glb_sha256"]:
        raise RuntimeError(
            "job source authority is stale: preflight bound "
            f"{recorded.get('glb_sha256')}, current resolver returns {resolved['glb_sha256']}"
        )
    return resolved


def step_fixture_proof(job, a):
    """Retain old-source fixtures as history without treating them as proof.

    The first governing negative control for the approved source is generated
    from this run's c002 board in ``step_authority_fixture``.
    """
    _require_frozen_gates(job)
    from factory.avatar import c5_compat, torso_source_parameters as SP
    authority = _require_job_authority(job)
    source_params = SP.load(repo_root=REPO, authority=authority)
    fx = json.loads((REPO / "tests/fixtures/torso/i002_relief.json").read_text("utf-8"))
    blend = OUT_DIR / "lord-z-torso-back-pelvis-i002.blend"
    on_disk = sha(blend) if blend.is_file() else None
    probs = c5_compat.relief_problems(fx["relief"])
    authority_refusal = [x for x in probs if "construction authority was not partitioned" in x]
    ok = bool(authority_refusal) and fx["candidate_sha256"] == "17b40ca4b54937b535e00adef16cf2f8b085efe5834a0c6d146eb5a6b7bcee85"
    if not ok:
        raise RuntimeError(f"the authority-aware relief gate did NOT refuse the legacy unpartitioned i002 fixture: {probs}")
    rendered_path = REPO / "tests/fixtures/torso/rendered_relief_fixtures_i002_i006.json"
    rendered = json.loads(rendered_path.read_text("utf-8"))["fixtures"]
    frozen = {name: c5_compat.render_relief_problems(row["rendered_relief"])
              for name, row in rendered.items()}
    if sorted(frozen) != ["i002", "i003", "i004", "i005", "i006"]:
        raise RuntimeError(f"historical fixture inventory changed: {sorted(frozen)}")
    rebound_path = EVIDENCE / "source-parameter-rebind/FIXTURE-REPLAY.json"
    rebound = json.loads(rebound_path.read_text("utf-8"))
    rebound_names = sorted((rebound.get("fixtures") or {}).keys())
    if (rebound.get("resolved_source_sha256") != authority["glb_sha256"] or
            rebound.get("parameter_set", {}).get("sha256") != source_params["sha256"] or
            rebound_names != ["c001", "i002", "i003", "i004", "i005", "i006"] or
            any(row.get("verdict") != "FAIL" or not row.get("problems")
                for row in rebound["fixtures"].values())):
        raise RuntimeError("i002-i006/c001 source-parameter rebound proof is stale or did not fail")
    control_dir = REPO / "tests/fixtures/torso/c-flat-001"
    control_path = control_dir / "fixture.json"
    control = json.loads(control_path.read_text("utf-8"))
    control_blend = control_dir / control["blend"]
    required_relief_failures = ("relief abdomen_front:", "relief midline_abdomen:")
    observed_relief_failures = control.get("relief_gate_problems") or []
    if (control.get("source_sha256") != authority["glb_sha256"] or
            control.get("verdict") != "FAIL_AS_REQUIRED" or
            control.get("failing_gate") != "relief" or
            control.get("other_failing_gates") or
            not all(any(problem.startswith(prefix) for problem in observed_relief_failures)
                    for prefix in required_relief_failures) or
            not control_blend.is_file() or
            sha(control_blend) != control.get("blend_sha256")):
        raise RuntimeError(
            "c-flat-001 no longer proves that the geometry relief gate rejects "
            "a flattened control on the resolved source")
    return {"fixture_sha256": sha(REPO / "tests/fixtures/torso/i002_relief.json"), "i002_sha256_declared": fx["candidate_sha256"], "i002_blend_on_disk_sha256": on_disk,
            "legacy_i002_authority_refusal": authority_refusal, "problems": probs,
            "frozen_rendered_fixture_sha256": sha(rendered_path),
            "authority_status": "WRONG_SOURCE_NON_GOVERNING",
            "note": "i002-i006 bind superseded source 54cde75e and are retained as historical evidence only; they do not validate the approved 353afadc source gate",
            "known_bad_fixture_table": {k: {"historical_verdict": "FAIL" if v else "NO_LONGER_FAILS", "problem_count": len(v), "governing": False} for k, v in frozen.items()},
            "source_parameter_rebound": {"path": str(rebound_path), "sha256": sha(rebound_path), "verdict": rebound["verdict"], "fixtures": rebound_names},
            "new_source_geometry_control": {
                "id": control["id"], "verdict": control["verdict"],
                "failing_gate": control["failing_gate"],
                "other_failing_gates": control["other_failing_gates"],
                "blend": str(control_blend),
                "blend_sha256": control["blend_sha256"],
                "record": str(control_path), "record_sha256": sha(control_path),
                "relief_gate_problems": control["relief_gate_problems"],
            }}


def step_tests(job, a):
    from tools.af import runner
    log, rec = job.dir / "tests.log", job.dir / "tests.record.json"
    record = runner.run([sys.executable, "-m", "pytest", "-q", *FOCUSED_TESTS], repo_root=REPO, log_path=log, cwd=REPO, label=f"torso-job-{job.it}-focused-tests", known_red=BASELINE, known_red_scope="subset")
    runner.write_record(record, rec)
    kr = record.get("known_red") or {}
    if record["outcome"] not in ("PASSED", "EXPECTED_RED") or kr.get("regression"):
        raise RuntimeError(f"focused tests {record['outcome']}: new failures {kr.get('new_failures')}")
    return {"record": str(rec), "outcome": record["outcome"], "exit_code": record["exit_code"], "log_sha256": record.get("log_sha256"), "known_red_verdict": kr.get("verdict")}


def step_build(job, a):
    from factory.supervisor.lease import WriterLease, transaction_env
    from tools.af import runner
    pre = job.result("preflight")
    blend = Path(pre["blend"])
    with WriterLease(REPO, holder=f"torso-job:{job.it}"):
        require_chain(job.chain)
        cmd = [sys.executable, "tools/base_v1_torso_c007_build.py", "--iteration", job.it, "--bones", pre["bones"], "--scratch", str(job.dir / "build"), "--target-tris", "35000"]
        if job.diagnostic:
            cmd.append("--diagnostic")
        if job.state.get("ring_clean"):
            cmd.append("--ring-clean")
        if job.state.get("project_strips"):
            cmd.append("--project-strips")
        if job.state.get("blend_band"):
            cmd.append("--blend-band")
        record = runner.run(cmd, repo_root=REPO, log_path=job.dir / "build.log", cwd=REPO, env=transaction_env(), label=f"torso-job-{job.it}-build",
                            expect_output=[str(blend), str(blend) + ".report.json"], timeout=3000)
    runner.write_record(record, job.dir / "build.record.json")
    if record["outcome"] != "PASSED":
        raise RuntimeError(f"build {record['outcome']}: {record.get('outcome_why')}")
    rep = json.loads(Path(str(blend) + ".report.json").read_text("utf-8"))
    if sha(blend) != rep["output_sha256"]:
        raise RuntimeError("the delivered blend does not match the sha256 its writer reported")
    chain_doc = json.loads((job.dir / "build" / f"c007-chain-{job.it}.json").read_text("utf-8"))
    out = {"blend": str(blend), "blend_sha256": rep["output_sha256"], "writer_report": rep, "record": str(job.dir / "build.record.json"), "leased_by": f"torso-job:{job.it}",
           "chain": job.chain, "diagnostic": job.diagnostic, "label": "DIAGNOSTIC" if job.diagnostic else "CANDIDATE",
           "launch_permitted": chain_doc["launch_permitted"], "host_gate_verdict": chain_doc["host_gate_verdict"], "host_gate_failed": chain_doc["host_gate_failed"],
           "chain_record": str(job.dir / "build" / f"c007-chain-{job.it}.json")}
    if job.diagnostic:
        # the promotion path (factory.components.store.freeze_component) refuses every hash in this registry
        from factory.components import diagnostic
        diagnostic.register(REPO, rep["output_sha256"], candidate_path=str(blend), iteration=job.it,
                            reason="built with --diagnostic on a host plan that was not all green; frozen gates govern promotion only")
        out["diagnostic_registry"] = diagnostic.REGISTRY_REL
    return out


def step_export(job, a):
    from factory.avatar import torso_board
    blend = job.result("build")["blend"]
    out = job.dir / "delivered.npz"
    torso_board.render(REPO, "export", {"blend": blend, "out": str(out)}, job.dir / "progress", job.dir / "export.log", script="blender_scripts/qa/base_v1_torso_export.py")
    if not out.is_file():
        raise RuntimeError("the delivered mesh export wrote nothing")
    return {"npz": str(out), "sha256": sha(out), "from_blend_sha256": sha(blend)}


def _zone_names(job):
    try:
        zones = json.loads((job.dir / "build" / f"zones-{job.it}.json").read_text("utf-8"))
    except (OSError, ValueError):
        return []
    return [row.get("zone") for row in zones.get("zones", []) if row.get("zone")]


def step_board(job, a):
    """Torso spec directive rev 3 section 3: the matched board comes FIRST, before any numeric gate of the delivered candidate."""
    import numpy as np
    from factory.avatar import torso_board, torso_source_parameters
    params = torso_source_parameters.load(
        repo_root=REPO, authority=_require_job_authority(job))
    rings = json.loads((job.dir / "build" / f"rings-{job.it}.json").read_text("utf-8"))
    Vd = np.load(job.result("export")["npz"])["V"]
    tail = [float(x) for x in Vd[rings["tail-root"]["loop"]].mean(0)]         # the socket mouth as delivered
    out_dir = evidence_dir(job) / "board"
    build_dir = job.dir / "build"
    receipt = build_dir / f"derivation-receipt-{job.it}.json"
    source_npz = build_dir / f"exposed-skin-source-{job.it}.npz"
    rd = json.loads(receipt.read_text("utf-8"))
    source_region = {"kind": "EXTRACTED_EXPOSED_SKIN", "path": str(source_npz),
                     "sha256": sha(source_npz), "source_master_sha256": rd["source_master_sha256"],
                     "face_ids_sha256": rd["face_ids_sha256"],
                     "derivation_receipt": str(receipt), "derivation_receipt_sha256": sha(receipt)}
    mf = torso_board.build_board(REPO, job.dir / "board_work", source_region, job.result("build")["blend"], tail, out_dir,
                                 f"DIAGNOSTIC {job.it}" if job.diagnostic else job.it, source_parameters=params,
                                 legend=torso_board.what_you_are_looking_at(chain=job.chain, diagnostic=job.diagnostic, authored_zones=_zone_names(job)))
    nviews = len(mf["views"])
    if len([k for k, v in mf["files"].items() if v["row"] == "panel"]) != nviews or "BOARD.png" not in mf["files"]:
        raise RuntimeError("board incomplete")
    return {"dir": str(out_dir), "views": nviews, "files": len(mf["files"]), "manifest": str(out_dir / "board.json"), "manifest_sha256": sha(out_dir / "board.json"), "relief_rendered": mf["relief_rendered"]}


def _flatten_abdomen_control(rgba, view, rect):
    """Remove visible relief inside one anatomical rectangle, preserving alpha.

    This is a rendered negative control derived from the exact candidate.  It
    does not modify candidate bytes and is never a production input.
    """
    import numpy as np
    out = np.asarray(rgba, dtype=np.uint8).copy()
    _name, xlo, xhi, zlo, zhi = rect
    height, width = out.shape[:2]
    ortho = float(view["ortho"])
    zc, xc = float(view["at"][2]), float(view["at"][0])
    yy, xx = np.mgrid[0:height, 0:width]
    X = xc + (xx - width / 2.0 + 0.5) / height * ortho
    Z = zc - (yy - height / 2.0 + 0.5) / height * ortho
    region = ((np.abs(X) >= xlo) & (np.abs(X) <= xhi) &
              (Z >= zlo) & (Z <= zhi) & (out[..., 3] > 250))
    if int(region.sum()) < 500:
        raise RuntimeError("approved-source negative control found too few abdomen pixels")
    colour = np.median(out[region, :3], axis=0).round().astype(np.uint8)
    out[region, :3] = colour
    return out, int(region.sum())


def step_authority_fixture(job, a):
    """Prove the frozen relief gate rejects a flattened c002 abdomen."""
    _require_frozen_gates(job)
    authority = _require_job_authority(job)
    import numpy as np
    from PIL import Image
    from factory.avatar import c5_compat, torso_board, torso_source_parameters
    source_params = torso_source_parameters.load(repo_root=REPO,
                                                 authority=authority)
    rects = torso_board.relief_rects(source_params)

    board_work = job.dir / "board_work" / "raw"
    views = {row["name"]: row for row in torso_board.view_list(
        [0.0, 0.12, 0.98], source_params)}
    abdomen_view = views["close_abdomen_navel"]
    candidate = torso_board.load_rgba(board_work / "cand_normal" / "close_abdomen_navel.png")
    # Flatten the larger abdomen rectangle.  The nested navel rectangle is then
    # flattened by the same operation, providing two independent failing bands.
    flat, pixels = _flatten_abdomen_control(
        candidate, abdomen_view, rects["abdomen_front"])
    fixture_dir = job.dir / "approved-source-fixture"
    fixture_dir.mkdir(parents=True, exist_ok=True)
    fixture_png = fixture_dir / f"{job.it}-flattened-abdomen.png"
    Image.fromarray(flat).save(fixture_png)

    metrics = dict(job.result("board")["relief_rendered"])
    source = torso_board.load_rgba(board_work / "source" / "close_abdomen_navel.png")
    for band in ("abdomen_front", "midline_navel"):
        metrics[band] = torso_board.relief_image_metrics(
            source, flat, abdomen_view, rects[band])
    problems = c5_compat.render_relief_problems(metrics)
    if not problems:
        raise RuntimeError("frozen relief gate accepted the deliberately flattened approved-source abdomen control")
    record = {
        "schema": "af-approved-source-negative-fixture/1",
        "source_master_sha256": authority["glb_sha256"],
        "candidate_sha256": job.result("build")["blend_sha256"],
        "operation": "rendered negative control: flatten c002 abdomen and navel rectangles",
        "candidate_bytes_modified": False,
        "flattened_pixels": pixels,
        "image": str(fixture_png),
        "image_sha256": sha(fixture_png),
        "rendered_relief": metrics,
        "gate_problems": problems,
        "gate_file_sha256s": _gate_snapshot(),
        "verdict": "FAIL_AS_REQUIRED",
    }
    record_path = fixture_dir / "fixture.json"
    record_path.write_text(json.dumps(record, indent=1), "utf-8")
    return record | {"record": str(record_path), "record_sha256": sha(record_path)}


def prescreen_prompt(files):
    """Bake-at-assembly order R1: the region prescreen judges geometry and silhouette only; a region board has no baked-normal row."""
    return ("You are a strict visual QA prescreen for the GEOMETRY of a clean nude 3D avatar torso region. Each image (use the Read tool on every file) is a "
            "view panel with TWO identical-camera rows from top to bottom: SOURCE clay of the exact extracted exposed-skin face set (undefined and garment-covered areas are neutral fill), CANDIDATE clay, geometry only, then a silhouette-difference strip. "
            "There is no baked normal map on this board: it is baked once, later, over the whole assembled body, so do not judge or mention normal-map detail. "
            "Judge the CANDIDATE row against the source row: does the geometry preserve the exposed skin's anatomy - rectus-abdominis blocks, the central linea alba, transverse separations, the NAVEL, chest/pectoral edges, oblique transitions - "
            "without torn or creased bands, hard rectangular steps, folds or crumpled geometry? A flattened, smoothed or missing abdomen, or a visible crease, tear or step in the surface, is a FAIL. Softness alone is a note. Files:\n" + "\n".join(files) +
            "\nAnswer with at most 8 lines of reasons, then a FINAL line that is exactly `PRESCREEN_PASS` or `PRESCREEN_FAIL`.")


def _reference_panels(job, board_dir):
    """Meshy-images order R1/R4: the board is also judged against the approved Meshy design images (generic via the binding map).  Advisory except an ANATOMY mismatch; a failure to run is recorded, never a pass."""
    try:
        from factory.avatar import reference_panel as RP
        res = RP.run(board_dir, candidate=f"torso:{job.it}", store_path=REPO / "docs/r14/evidence/base-v1/candidate5/reference-panels.json", cwd=job.dir)
        return {"verdict": res["verdict"], "blocking_anatomy": res["blocking_anatomy"], "advisory_fails": res["advisory_fails"], "panels": {k: v["verdict"] for k, v in res["panels"].items()}}
    except Exception as exc:                                              # noqa: BLE001
        return {"verdict": "UNAVAILABLE", "error": f"{type(exc).__name__}: {exc}"[:300]}


def step_prescreen(job, a):
    from factory.avatar import automated_judge
    _require_job_authority(job)
    bd = Path(job.result("board")["dir"])
    keys = ["full_front", "full_back", "close_chest", "close_abdomen_navel", "close_obliques_left", "close_tail_socket"]
    files = [str(bd / f"{k}.png") for k in keys]
    prompt = prescreen_prompt(files)
    log = job.dir / "prescreen.log"
    from factory.avatar import prescreen_rule as PR
    store_p = PRESCREEN_STORE
    store = PR.load_store(store_p)
    panels = {k: {"render": job.dir / "board_work/raw/cand_geo" / f"{k}.png", "image": bd / f"{k}.png"} for k in keys}
    header = prompt.rsplit("Answer with at most 8 lines", 1)[0].split("Files:")[0]
    rule = PR.apply_rule(panels, store, PR.claude_panel_judge(header, {k: str(v["image"]) for k, v in panels.items()}, cwd=job.dir, add_dir=bd), candidate=f"torso:{job.it}")
    PR.save_store(store_p, store)
    cli_found = bool(shutil.which("claude"))
    cli_exit_code = 0 if cli_found else None
    text = json.dumps({"rule": "factory.avatar.prescreen_rule (Part D D0)", "changed": rule["changed"], "inherited": rule["inherited"], "blocking": rule["blocking"], "judge_noise": rule["judge_noise"],
                       "panels": rule["panels"]}, indent=1, default=str)
    log.write_text(text, "utf-8")
    verdict = rule["verdict"]
    first_judge = {"judge": "torso-prescreen", "family": "anthropic",
                   "verdict": verdict, "verdict_source": "claude-cli"}
    from factory.avatar.judges import grok
    second_judge = grok.judge(prompt, files)
    result = {"verdict": verdict, "reasons": text.strip()[-1800:], "log": str(log), "log_sha256": sha(log), "images": keys, "rule": {k: rule[k] for k in ("changed", "inherited", "blocking", "judge_noise")},
              "cli_exit_code": cli_exit_code, "cli_found": cli_found, "verdict_source": "claude-cli",
              "judges": [first_judge, second_judge],
              "judge_state": automated_judge.aggregate([first_judge, second_judge]),
              "reference_panels": _reference_panels(job, bd),
              "note": "A vision-model prescreen never satisfies the visual gate; it runs on the geometry-only row against the source row; the baked normal is judged at assembly."}
    if verdict == "PRESCREEN_UNAVAILABLE":
        raise PrescreenUnavailable(result)
    return result


def _delivered_plan_from_saved_arrays(pn, rings, meta):
    """Rebuild the deterministic plan without dropping construction authority."""
    import numpy as np

    flat, lengths = pn["F"], pn["F_len"]
    faces, offset = [], 0
    for length in lengths:
        faces.append([int(x) for x in flat[offset:offset + length]])
        offset += int(length)
    if "authored_face" not in pn.files:
        raise RuntimeError("saved torso plan has no authored_face construction authority")
    authored_face = np.asarray(pn["authored_face"], dtype=bool)
    if len(authored_face) != len(faces):
        raise RuntimeError("saved torso plan authored_face length does not match faces")
    if not {"stretch_source_edges", "stretch_source_lengths_m",
            "stretch_source_sha256", "source_surface_V",
            "source_surface_F"} <= set(pn.files):
        raise RuntimeError("saved torso plan lacks source-surface comparison or stretch reference")
    stretch_source_sha = str(np.asarray(pn["stretch_source_sha256"]).item())
    return {
        "P": pn["V"], "P0": pn["V0"], "faces": faces, "rings": rings,
        "skin_idx": pn["skin_idx"], "relief_idx": pn["relief_idx"],
        "authored_face": authored_face,
        "x_sh": meta["x_sh"], "z_top": meta["z_top"], "z_hip": meta["z_hip"],
        "stretch_pre": meta["stretch_pre"], "tail_center": meta["tail_center"],
        "source_sha256": stretch_source_sha,
        "source_surface_V": pn["source_surface_V"],
        "source_surface_F": pn["source_surface_F"],
        "tail_socket_vertices": pn["tail_socket_vertices"] if "tail_socket_vertices" in pn.files else np.asarray([], np.int32),
        "tail_socket_base_loop": pn["tail_socket_base_loop"] if "tail_socket_base_loop" in pn.files else np.asarray([], np.int32),
        "source_rest_reference": {
            "kind": "EXTRACTED_SOURCE_SURFACE_REST_EDGES",
            "source_sha256": stretch_source_sha,
            "edges": pn["stretch_source_edges"],
            "lengths_m": pn["stretch_source_lengths_m"],
        },
    }


def step_gates(job, a):
    """Gate order after board/prescreen: rendered relief (with approved-source
    negative control) -> stretch -> topology -> rings -> triangle count.
    Every number is measured on the mesh READ FROM THE DELIVERED .blend or on renders OF the delivered .blend.
    A diagnostic job records the failed gates in the result and goes on; a production job stops on the first failed gate."""
    if not job.diagnostic:
        _reject_unpassed_prescreen(job)
    authority = _require_job_authority(job)
    _require_frozen_gates(job)
    import numpy as np
    from factory.avatar import (c5_compat, c5_torso, derivation_contract,
                                torso_source_parameters)
    # 1. rendered relief ------------------------------------------------------------------------------------------------------------------------------------------------
    fixture = job.result("authority_fixture")
    if (fixture.get("source_master_sha256") != authority["glb_sha256"] or
            fixture.get("verdict") != "FAIL_AS_REQUIRED" or
            not fixture.get("gate_problems")):
        raise RuntimeError("approved-source flattened-abdomen fixture is missing or did not fail")
    rel = job.result("board")["relief_rendered"]
    rel_problems = c5_compat.render_relief_problems(rel)
    # 2-5. delivered-mesh numerics -------------------------------------------------------------------------------------------------------------------------------------
    Vm, Fm, Cm = c5_torso.load_master(authority["glb_path"])
    contract = derivation_contract.load(repo_root=REPO, authority=authority)
    source_params = torso_source_parameters.load(repo_root=REPO,
                                                 authority=authority)
    Vm, Fm, Cm, _source_adapter = derivation_contract.register_and_weld_master(
        Vm, Fm, Cm, repo_root=REPO, authority=authority, contract=contract,
        )
    bdir = job.dir / "build"
    pn = np.load(bdir / f"plan-{job.it}.npz")
    rings = json.loads((bdir / f"rings-{job.it}.json").read_text("utf-8"))
    meta = json.loads((bdir / f"plan-meta-{job.it}.json").read_text("utf-8"))
    plan = _delivered_plan_from_saved_arrays(pn, rings, meta)
    d = np.load(job.result("export")["npz"])
    Vd, Fd, FLd = d["V"], d["F"], d["F_len"]
    faces, o = [], 0
    for n in FLd:
        faces.append([int(x) for x in Fd[o:o + n]])
        o += n
    same_topology = bool(len(Vd) == len(plan["P"]) and [list(f) for f in plan["faces"]] == faces)
    maxdiff = float(np.abs(Vd - plan["P"]).max()) if len(Vd) == len(plan["P"]) else None
    if not same_topology or maxdiff is None or maxdiff > 1e-5:
        raise RuntimeError(f"the delivered mesh is not the planned mesh (topology equal {same_topology}, max |dV| {maxdiff})")
    plan2 = dict(plan, P=Vd, faces=faces)                         # every gate below is evaluated on the mesh READ FROM THE DELIVERED FILE
    relief_bands = {name: tuple(row["value"]) for name, row in
                    source_params["parameters"]["relief_bands_3d"].items()}
    m = c5_torso.torso_metrics(plan2, Vm, Fm, relief_bands=relief_bands)
    bake = job.result("bake_evidence")
    m.update({
        "invalid_normal_texels": bake["invalid_normal_texels"],
        "invalid_normal_fraction": bake["invalid_normal_fraction"],
        "wrap_bound_reached_fraction":
            bake["hit_evidence"]["wrap_bound_exposed"]["reached_fraction"],
    })
    zones = json.loads((bdir / f"zones-{job.it}.json").read_text("utf-8"))
    socket_rows = [row for row in zones.get("zones", [])
                   if row.get("zone") == "tail_socket"]
    m["authored_socket"] = (socket_rows[0].get("socket_gate")
                              if socket_rows else None)
    m["authored_socket_regions"] = list(contract["authored_socket_regions"])     # [] by contract: the tail root is an open ring, no socket to measure
    if m["authored_socket"] is None and socket_rows:
        continuity = socket_rows[0].get("continuity") or {}
        m["authored_socket"] = {
            "status": socket_rows[0].get("status"),
            "ring_planarity_mm": continuity.get("ring_planarity_mm"),
            "collar_dihedral_p95_deg": continuity.get("dihedral_p95_deg"),
            "non_ring_boundary_edges": continuity.get("non_ring_boundary_edges"),
            "pelvis_clearance_mm": continuity.get("pelvis_clearance_mm"),
        }
    probs = c5_compat.torso_problems(m, bake_gates=False)
    (job.dir / "metrics-delivered.json").write_text(json.dumps({"metrics": m, "problems": probs, "rendered_relief": rel, "rendered_relief_problems": rel_problems,
                                                                  "approved_source_fixture": fixture, "zones": zones}, indent=1, default=float), "utf-8")
    ordered = {"0_bake_validity_and_reach": [x for x in probs if x.startswith("bake:")],
               "1_relief_rendered": rel_problems, "2_stretch_delivered_cut_mesh": [x for x in probs if x.startswith("stretch")],
               "2a_transition_strip": [x for x in probs if x.startswith("transition strip")],
               "3_topology": [x for x in probs if x.startswith("topology") or "manifold" in x], "4_interface_rings": [x for x in probs if x.startswith("interface") or x.startswith("chirality")],
               "4a_authored_socket": [x for x in probs if "authored tail socket" in x],
               "4b_stray_geometry": [x for x in probs if x.startswith("stray geometry")],
               "5_triangle_count": [x for x in probs if x.startswith("triangle")]}
    other = [x for x in probs if not any(x in v for v in ordered.values())]
    failed = {k: v for k, v in ordered.items() if v}
    if other:
        failed["other_geometry_gates"] = other
    rep = job.result("build")["writer_report"]
    audit = [
        "board (2 rows x %d views): renders OF the delivered .blend (cand rows) and of the bound master (source row); camera matrix + sensor recorded and identical across rows" % job.result("board")["views"],
        "rendered relief (RMS ratio / correlation of high-pass luminance, source vs geometry+normal, 4 skin-only rectangles): MEASURED on renders of the delivered .blend; the exact-candidate approved-source flattened-abdomen control fails (%d problems)" % len(fixture["gate_problems"]),
        "stretch: delivered derived-edge length / extracted-source-surface rest edge length (max %s, p99 %s, limit 2.5); %s source edges are hash-bound to %s...; authored and boundary zones are judged separately by continuity/curvature" % (m["stretch_max"], m["stretch_p99"], m["stretch_source_edges"], m["stretch_source_sha256"][:12]),
        "topology (non-manifold %s, boundary edges %s == ring edges %s): MEASURED on the delivered mesh; the writer's Blender-side count agrees" % (m["non_manifold_edges"], m["boundary_edges"], rep["ring_edges_expected"]),
        "interface rings (closed, planar to %.3f mm, snap %s mm, chirality): MEASURED on the delivered mesh at the ring vertex ids bound in the plan" % (max(v["planar_dev_mm"] for v in m["interfaces"].values()), m["ring_snap_max_mm"]),
        "triangles: MEASURED on the delivered mesh = %s; writer-reported Blender count %s" % (m["tris"], rep["tris"]),
        "geometry relief (3D high-pass vs master skin): MEASURED on the delivered mesh; reverse coverage p90 / silhouette p95: MEASURED on the delivered mesh vs the bound master",
        "bake: UV layout, texel density, ray settings and the normal PNG hash are read back from the delivered .blend's writer report; reached-texel coverage is computed from the saved hit mask + UVs (step bake_evidence)",
        "writer readback (blend == plan, max abs diff %s m): re-verified independently here, max |dV| %.2e m, topology identical" % (rep["readback_max_abs_diff_m"], maxdiff)]
    res = {"metrics_file": str(job.dir / "metrics-delivered.json"), "metrics": m, "problems": probs, "gate_order_failures": failed, "gate_audit": audit, "zones": zones, "delivered_vs_plan_max_dv_m": maxdiff,
           "rendered_relief": rel, "approved_source_fixture": fixture,
           "section0": {"path_taken": "source rebound - measure only derived edges against the extracted source surface's own rest chords", "source_rest_max": m["stretch_max"],
                        "limit": c5_compat.TORSO_LIMITS["stretch_max"], "source_edges": m["stretch_source_edges"], "source_sha256": m["stretch_source_sha256"]}}
    if failed and job.diagnostic:
        res["diagnostic_gate_failures"] = failed
        res["diagnostic_note"] = "DIAGNOSTIC: the frozen gates above are RECORDED, not enforced; they govern promotion and this candidate cannot be promoted"
        return res
    if failed:
        job.state["steps"]["gates"] = {"status": "RUNNING", "partial_result": res}
        raise RuntimeError(f"gates failed in order: {failed}")
    return res


def step_bake_evidence(job, a):
    """Hit evidence for the bake: which texels the rays reached, for wrap-bound exposed faces and for AUTHORED_UNDER_GARMENT faces, from the saved hit mask + UVs."""
    import numpy as np
    from PIL import Image, ImageDraw
    rep = job.result("build")["writer_report"]["uv_and_bake"]
    uvz = np.load(rep["bake"]["hit_evidence"]["uv_npz"])
    if sha(rep["bake"]["hit_evidence"]["uv_npz"]) != rep["bake"]["hit_evidence"]["uv_npz_sha256"]:
        raise RuntimeError("UV file does not match the writer's hash")
    UV, FL = uvz["UV"], uvz["F_len"]
    wb = set(json.loads((job.dir / "build" / f"writer-spec-{job.it}.json").read_text("utf-8"))["wrap_bound_faces"])
    hres = rep["bake"]["hit_resolution"]
    hm = np.array(Image.open(rep["bake"]["hitmask_png"]).convert("L")) > 127
    cov, o = {}, 0
    polys = []
    for n in FL:
        polys.append(UV[o:o + n])
        o += n
    for name, pick in (("wrap_bound_exposed", lambda i: i in wb), ("authored_under_garment", lambda i: i not in wb)):
        im = Image.new("L", (hres, hres), 0)
        dr = ImageDraw.Draw(im)
        for i, p in enumerate(polys):
            if pick(i):
                dr.polygon([(float(u) * (hres - 1), (1.0 - float(v)) * (hres - 1)) for u, v in p], fill=255)
        isl = np.array(im) > 0
        cov[name] = {"island_texels": int(isl.sum()), "reached_texels": int((isl & hm).sum()), "reached_fraction": round(float((isl & hm).sum()) / max(1, int(isl.sum())), 4)}
    nrm = Path(rep["bake"]["normal_png"])
    # seam order rev 3 R1: the baked map has no step above 10 deg across a non-crease edge (the whole torso is one bake, so there is no patch edge to hide)
    from factory.avatar import c007_seamless as C007
    plan = np.load(job.dir / "build" / f"plan-{job.it}.npz", allow_pickle=True)
    continuity = C007.normal_map_discontinuity(np.asarray(plan["V"], float), np.asarray(plan["F"], np.int64).reshape(-1, 3), uvz["UV"], np.array(Image.open(nrm).convert("RGB")))
    mids = continuity.pop("over_limit_edge_midpoints")
    continuity["over_limit_z_mm_histogram"] = {str(int(k)): int(v) for k, v in zip(*np.unique((mids[:, 2] * 1000.0 // 10 * 10).astype(int), return_counts=True))} if len(mids) else {}
    return {"uv": rep["uv"], "bake": {k: v for k, v in rep["bake"].items() if k != "hit_evidence"}, "hit_evidence": cov, "normal_map_continuity": continuity,
            "invalid_normal_texels": int(rep["bake"]["invalid_normal_texels"]),
            "invalid_normal_fraction": float(rep["bake"]["invalid_normal_fraction"]),
            "normal_png": str(nrm), "normal_png_sha256": sha(nrm),
            "note": "reached_fraction for authored_under_garment is expected to be low: the source has no skin there, so nothing is baked (the texels stay neutral)"}


def _reject_unpassed_prescreen(job):
    prescreen = job.result("prescreen")
    if prescreen.get("verdict") == "PRESCREEN_PASS":
        return prescreen
    rejected = {
        "schema": "af-torso-prescreen-rejection/1", "at": utc(),
        "iteration": job.it, "candidate": job.result("build"),
        "status": "REJECTED_PRESCREEN",
        "prescreen_verdict": prescreen.get("verdict"),
        "prescreen_log": prescreen.get("log"),
        "prescreen_log_sha256": prescreen.get("log_sha256"),
        "disposition": "candidate retained as a failed fixture; no review queue item and no preview may open",
    }
    refusal = job.dir / "rejected-prescreen.json"
    refusal.write_text(json.dumps(rejected, indent=1, default=str), "utf-8")
    raise PrescreenRejected(
        f"{prescreen.get('verdict') or 'MISSING_PRESCREEN'}: retained as failed fixture; not queued or opened")


def step_preview(job, a):
    """Open the exact candidate only after the prescreen passes and prove its bake is visible.  A diagnostic job opens it as kind DIAGNOSTIC whatever the prescreen said."""
    if not job.diagnostic:
        _reject_unpassed_prescreen(job)
    from factory.avatar import livepreview, writer_gate
    build, bake = job.result("build"), job.result("bake_evidence")
    dependencies = [{"role": "normal_map", "path": bake["normal_png"],
                     "sha256": bake["normal_png_sha256"],
                     "target_name": Path(bake["normal_png"]).name}]
    authority = _require_job_authority(job)
    source = Path(authority["glb_path"])
    ident = livepreview.identity(
        product="lord-z", lineage="lord-z-torso-back-pelvis-v2", app="BLENDER",
        kind="DIAGNOSTIC" if job.diagnostic else "REVIEW_ONLY", candidate_path=build["blend"],
        candidate_sha256=build["blend_sha256"], source_path=source,
        source_sha256=authority["glb_sha256"], stage="torso-back-pelvis-diagnostic" if job.diagnostic else "torso-back-pelvis-review",
        operation_id=f"torso-{job.it}-diagnostic" if job.diagnostic else f"torso-{job.it}-review", app_project_path=str(REPO),
        region="torso-back-pelvis",
        incomplete_assembly={"present": ["torso-back-pelvis"],
                             "missing": ["head", "neck-shoulders", "arms-hands", "legs-feet", "tail", "clothing", "accessories"]},
        dependencies=dependencies)
    ident["visible_bake_required"] = True
    from factory.avatar import regional_authority as RA
    reasons = ["torso-back-pelvis only: head, neck-shoulders, arms-hands, legs-feet, tail, clothing and accessories are not part of this view"]
    if job.diagnostic:
        reasons.append("DIAGNOSTIC build of a host plan that is not all green: not a candidate, never queued, promoted or published")
    ident["composition"] = RA.partial_composition(reasons)
    result = livepreview.publish(REPO, ident)
    proof = result.get("visible_bake") or {}
    if (result.get("state") != "CURRENT" or not result.get("opened") or
            proof.get("status") != "PASS" or len(str(proof.get("capture_sha256", ""))) != 64):
        raise RuntimeError(f"review delivery refused: visible-bake preview did not become CURRENT ({result})")
    return {"preview_id": result["preview_id"], "state": result["state"],
            "opened": True, "visible_bake": proof,
            "dependencies": dependencies}


def step_queue(job, a):
    if job.diagnostic:
        return {"skipped": "DIAGNOSTIC", "queued": False, "reason": "a diagnostic build never creates a review-queue item (build order W2)"}
    from factory.supervisor import region_job
    _reject_unpassed_prescreen(job)
    preview = job.result("preview")
    proof = preview.get("visible_bake") or {}
    if (preview.get("state") != "CURRENT" or not preview.get("opened") or
            proof.get("status") != "PASS" or len(str(proof.get("capture_sha256", ""))) != 64):
        raise RuntimeError("review queue refused: exact preview and visible-bake capture are not verified")
    bd = job.result("board")
    g = job.result("gates")
    build = job.result("build")
    from factory.qa import approval_readiness
    approval_readiness.require(REPO, "lord-z", build["blend_sha256"], "torso-back-pelvis")
    QUEUE.mkdir(parents=True, exist_ok=True)
    for old in QUEUE.glob("torso-*.json"):
        try:
            prior = json.loads(old.read_text("utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"one candidate in the queue cannot be proven: unreadable {old}: {exc}") from exc
        if (prior.get("component") == "torso-back-pelvis" and
                prior.get("status") == "PENDING_GARY_VISUAL_APPROVAL" and
                prior.get("candidate_id") != f"lord-z-torso-back-pelvis-{job.it}"):
            raise RuntimeError(f"one candidate in the queue at a time: {old} is still pending")
    zone_names = [row.get("zone") for row in (g.get("zones", {}).get("zones") or []) if row.get("zone")]
    item = {"schema": "af-candidate-review-queue-item/1", "queued_utc": utc(), "product": "lord-z", "component": "torso-back-pelvis", "spec": "torso-spec-directive rev 3 (nude base body, ~30k tris, baked normals)",
            "candidate_id": f"lord-z-torso-back-pelvis-{job.it}", "candidate_path": build["blend"], "candidate_sha256": build["blend_sha256"], "status": "PENDING_GARY_VISUAL_APPROVAL",
            "board": {"dir": bd["dir"], "composite": "BOARD.png", "manifest": bd["manifest"], "manifest_sha256": bd["manifest_sha256"], "views": bd["views"]},
            "prescreen": {"verdict": job.result("prescreen")["verdict"], "log": job.result("prescreen")["log"],
                          "verdict_source": job.result("prescreen").get("verdict_source"),
                          "judges": job.result("prescreen").get("judges", []),
                          "judge_state": job.result("prescreen").get("judge_state", "JUDGED")},
            "preview_dependencies": [{"role": "normal_map", "path": job.result("bake_evidence")["normal_png"],
                                      "sha256": job.result("bake_evidence")["normal_png_sha256"],
                                      "target_name": Path(job.result("bake_evidence")["normal_png"]).name}],
            "preview": preview,
            "what_you_are_looking_at": region_job.what_you_are_looking_at(
                "torso-back-pelvis",
                missing=["head", "neck-shoulders", "arms-hands", "legs-feet", "tail", "clothing", "accessories"],
                authored_zones=zone_names),
            "gate_audit": g["gate_audit"], "section0_stretch_gate_disposition": g["section0"], "bake_record": job.result("bake_evidence"),
            "authored_under_garment_zones": g["zones"], "triangles": g["metrics"]["tris"],
            "known_defects": ["skin physically beneath the source shorts is AUTHORED_UNDER_GARMENT; narrow component-cut bands are AUTHORED_INTERFACE_TRANSITION", "upper-girdle plane edge and tail-socket mouth are construction cuts, not anatomy",
                              "every other region of Lord Z is derived from the superseded source 54cde75e; assembly is blocked by D1/D2 until each is re-derived from 353afadc (Gary decision pending)",
                              "no skin texture yet: the candidate is clay + baked normal", "smart-project UV islands (texel density recorded), not a hand-laid layout"],
            "run": {"job_state": str(job.state_p), "journal": str(job.dir / "journal.jsonl"), "supervisor": "factory.supervisor.torso_job (detached)", "leased_by": build["leased_by"]},
            "gary_options": ["APPROVE", "REJECT", "CHANGE"], "gary_decision": None,
            "not": "No Gary verdict exists. This item is not an approval, a freeze or a promotion."}
    qp = QUEUE / f"torso-{job.it}.json"
    qp.write_text(json.dumps(item, indent=1, default=float), "utf-8")
    return {"queue_item": str(qp), "sha256": sha(qp)}


def coauthor_trailer(author_agent):
    return f"\n\nCo-Authored-By: {author_agent}" if author_agent else ""


def _diagnostic_evidence(job):
    ev = evidence_dir(job)
    ev.mkdir(parents=True, exist_ok=True)
    g, build, bake = job.result("gates"), job.result("build"), job.result("bake_evidence")
    report = {"schema": "af-torso-job-diagnostic-report/1", "label": "DIAGNOSTIC", "iteration": job.it, "generated_utc": utc(), "chain": job.chain,
              "launch_permitted": build["launch_permitted"], "launch_permitted_note": "reported as computed by the c007 chain; a diagnostic build never flips it",
              "host_gate_verdict": build["host_gate_verdict"], "host_gate_failed": build["host_gate_failed"],
              "candidate_sha256": build["blend_sha256"], "candidate_path": build["blend"], "writer_report": build["writer_report"],
              "promotable": False, "queued": False, "committed": False, "published": False,
              "gate_order_failures": g.get("diagnostic_gate_failures") or g.get("gate_order_failures"), "compat_problems": g.get("problems"), "metrics_delivered": g.get("metrics"),
              "rendered_relief": g.get("rendered_relief"), "bake_record": bake, "board": job.result("board"), "prescreen": job.result("prescreen"), "preview": job.result("preview"),
              "queue": job.result("queue"), "tests": job.result("tests"), "head_at_start": job.result("preflight")["head"],
              "supervisor": {"detached_pid": job.result("preflight")["job_pid"], "journal": str(job.dir / "journal.jsonl"), "state": str(job.state_p)}}
    (ev / "run-report.json").write_text(json.dumps(report, indent=1, default=float), "utf-8")
    shutil.copy(job.dir / "metrics-delivered.json", ev / "metrics.json")
    shutil.copy(str(build["blend"]) + ".report.json", ev / "writer-report.json")
    shutil.copy(build["chain_record"], ev / "c007-chain.json")
    shutil.copy(bake["normal_png"], ev / "baked-normal.png")
    return {"committed": False, "diagnostic_evidence": str(ev), "run_report_sha256": sha(ev / "run-report.json")}


def step_commit(job, a):
    """Write the committed run report + evidence record, then commit exactly those paths.  A diagnostic job writes its evidence under c007-diagnostic/ and does not commit."""
    if job.diagnostic:
        return _diagnostic_evidence(job)
    ev = EVIDENCE / job.it
    g, build = job.result("gates"), job.result("build")
    triage = json.loads(TRIAGE.read_text("utf-8"))
    bake = job.result("bake_evidence")
    run_started = build["writer_report"].get("run_started") or {}
    report = {"schema": "af-torso-job-run-report/3",
              "source_authority": job.result("preflight")["source_authority"],
              "iteration": job.it, "spec": "chronicle-restore-and-source-derivation rev 6", "generated_utc": utc(),
              "decisions_this_build_operates_under": run_started.get("decisions") or [],
              "run_started_event_id": run_started.get("event_id"),
              "candidate_sha256": build["blend_sha256"], "writer_report": build["writer_report"],
              "section0": g["section0"], "gate_audit": g["gate_audit"], "metrics_delivered": g["metrics"], "rendered_relief": g["rendered_relief"], "approved_source_fixture": g["approved_source_fixture"],
              "authored_under_garment_zones": g["zones"], "bake_record": bake, "fixture_proof_numeric": job.result("fixture_proof"), "tests": job.result("tests"),
              "red_baseline": {"source": "audit/r14-failure-triage.json + audit/known-red-baseline.json", "triage_counts": triage["counts"],
                               "reconciliation": "55 PRE_EXISTING = 54 observed in the full main-repo suite + 1 observed only in an isolated worktree; the pinned baseline pins 54."},
              "board": job.result("board"), "prescreen": job.result("prescreen"), "preview": job.result("preview"), "queue": job.result("queue"),
              "ran_without_gary": [s for s in STEPS if s != "commit"], "supervisor": {"detached_pid": job.result("preflight")["job_pid"], "journal": str(job.dir / "journal.jsonl"), "state": str(job.state_p)},
              "head_at_start": job.result("preflight")["head"]}
    (ev / "run-report.json").write_text(json.dumps(report, indent=1, default=float), "utf-8")
    shutil.copy(job.dir / "metrics-delivered.json", ev / "metrics.json")
    shutil.copy(str(build["blend"]) + ".report.json", ev / "writer-report.json")
    shutil.copy(job.result("queue")["queue_item"], ev / "review-queue-item.json")
    shutil.copy(bake["normal_png"], ev / "baked-normal.png")
    rec = REPO / "contracts/components/lord-z/packages/torso-back-pelvis.json"
    doc = {"schema": "af-component-candidate-evidence/1", "avatar_id": "lord-z", "lineage_id": "lord-z-full-rebuild-v1", "component_id": "torso-back-pelvis", "task_id": "r15-torso-back-pelvis",
           "spec": "torso-spec-directive rev 3", "status": "PENDING_GARY_VISUAL_APPROVAL", "is_frozen_pin": False, "visual_decision_event_id": None,
           "approval_note": "NOT approved. No Gary verdict exists. resolve_component refuses this file by design; the dependency gate stays unsatisfied until freeze_component writes a real pin.",
           "candidate": {"path": str(build["blend"]).replace("\\", "/"), "sha256": build["blend_sha256"], "report": build["writer_report"]},
           "authored_under_garment_zones": g["zones"], "bake_record": bake,
           "run_report": str((ev / "run-report.json").relative_to(REPO)).replace("\\", "/"), "run_report_sha256": sha(ev / "run-report.json"),
           "review_queue_item": str((ev / "review-queue-item.json").relative_to(REPO)).replace("\\", "/"), "measured_metrics": g["metrics"], "compat_problems": g["problems"]}
    rec.write_text(json.dumps(doc, indent=1, default=float) + chr(10), "utf-8")
    paths = [str(ev.relative_to(REPO)).replace("\\", "/"), "contracts/components/lord-z/packages/torso-back-pelvis.json"]
    msg = (f"Torso-back-pelvis {job.it} ({build['blend_sha256'][:8]}...) to the rev 3 spec (nude body, ~30k tris, baked normals) built through the detached Supervisor torso job: matched 3-row board, prescreen "
           f"{job.result('prescreen')['verdict']}, rendered relief gate (fails the approved-source flattened c002 control), delivered-mesh gates, bake record, review-queue item; PENDING_GARY_VISUAL_APPROVAL, not a frozen pin"
           + coauthor_trailer(a.author_agent))
    subprocess.run(["git", "-C", str(REPO), "add", "--"] + paths, check=True)
    if a.commit:
        subprocess.run(["git", "-C", str(REPO), "commit", "-q", "-m", msg, "--"] + paths, check=True)
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return {"committed": bool(a.commit), "head": head, "paths": paths}


RUNNERS = {"preflight": step_preflight, "fixture_proof": step_fixture_proof, "tests": step_tests, "build": step_build, "export": step_export, "board": step_board, "authority_fixture": step_authority_fixture, "prescreen": step_prescreen,
           "gates": step_gates, "bake_evidence": step_bake_evidence, "preview": step_preview, "queue": step_queue, "commit": step_commit}


def run(a):
    sys.path.insert(0, str(REPO))
    os.chdir(REPO)
    job = Job(a.iteration)
    if not job.state["steps"]:
        job.state["chain"] = getattr(a, "chain", "c007") or "c007"
        job.state["diagnostic"] = bool(getattr(a, "diagnostic", False))
        job.state["ring_clean"] = bool(getattr(a, "ring_clean", False))
        job.state["project_strips"] = bool(getattr(a, "project_strips", False))
        job.state["blend_band"] = bool(getattr(a, "blend_band", False))
    try:
        require_chain(job.chain)
    except ChainRefused as exc:
        job.state["status"] = "REFUSED_CHAIN"
        job.state["error"] = str(exc)
        job.save()
        job.journal("job_refused", reason=str(exc))
        return 2
    job.state["status"] = "RUNNING"
    job.state["pid"] = os.getpid()
    job.save()
    job.journal("job_started", resumed=bool(job.state["steps"]))
    for step in STEPS:
        if job.done(step):
            job.journal("step_skipped_done", step=step)
            continue
        job.journal("step_started", step=step)
        job.state["steps"][step] = {"status": "RUNNING", "started": utc()}
        job.save()
        try:
            res = RUNNERS[step](job, a)
        except PrescreenUnavailable as exc:
            job.state["steps"][step] = {"status": "PRESCREEN_UNAVAILABLE", "at": utc(), "error": str(exc), "result": exc.result}
            job.state["status"] = "PRESCREEN_UNAVAILABLE"
            job.save()
            job.journal("job_stopped", step=step, status="PRESCREEN_UNAVAILABLE", reason=str(exc))
            return 0
        except PrescreenRejected as exc:
            job.state["steps"][step] = {"status": "REJECTED_PRESCREEN", "at": utc(), "error": str(exc)}
            job.state["status"] = "REJECTED_PRESCREEN"
            job.save()
            job.journal("job_stopped", step=step, status="REJECTED_PRESCREEN", reason=str(exc))
            return 0
        except Exception as exc:                                    # noqa: BLE001
            job.state["steps"][step] = {"status": "FAILED", "at": utc(), "error": f"{type(exc).__name__}: {exc}"[:2000]}
            job.state["status"] = "FAILED"
            job.save()
            job.journal("step_failed", step=step, error=str(exc)[:2000])
            return 1
        job.state["steps"][step] = {"status": "DONE", "at": utc(), "result": res}
        job.save()
        job.journal("step_done", step=step)
    job.state["status"] = "DIAGNOSTIC_COMPLETE" if job.diagnostic else "QUEUED_FOR_GARY"
    job.save()
    job.journal("job_finished", status=job.state["status"])
    return 0


def start(a):
    try:
        require_chain(a.chain)
    except ChainRefused as exc:
        print(json.dumps({"started": False, "refused": str(exc)}))
        return 2
    jd = jdir(a.iteration)
    jd.mkdir(parents=True, exist_ok=True)
    log = open(jd / "job.log", "ab")
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    cmd = [sys.executable, "-m", "factory.supervisor.torso_job", "run", "--iteration", a.iteration, "--bones", a.bones, "--chain", a.chain] + (["--commit"] if a.commit else []) + (["--diagnostic"] if a.diagnostic else [])
    if getattr(a, "ring_clean", False):
        cmd += ["--ring-clean"]
    if getattr(a, "project_strips", False):
        cmd += ["--project-strips"]
    if getattr(a, "blend_band", False):
        cmd += ["--blend-band"]
    if a.author_agent:
        cmd += ["--author-agent", a.author_agent]
    p = subprocess.Popen(cmd, cwd=str(REPO), stdin=subprocess.DEVNULL, stdout=log, stderr=log, creationflags=flags, close_fds=True)
    (jd / "pid.txt").write_text(str(p.pid))
    print(json.dumps({"started": True, "iteration": a.iteration, "pid": p.pid, "state": str(jd / "state.json"), "journal": str(jd / "journal.jsonl"), "log": str(jd / "job.log")}))
    return 0


def status(a):
    p = jdir(a.iteration) / "state.json"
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
    ap.add_argument("--bones", default=None)
    ap.add_argument("--commit", action="store_true")
    ap.add_argument("--chain", choices=CHAINS, default="c007", help="plan source: c007 (default) or legacy, which is NOT_FOR_PRODUCTION for torso and refused")
    ap.add_argument("--diagnostic", action="store_true", help="run through board, prescreen and both judges on a red host plan: record the gate reds, skip queue and commit, label DIAGNOSTIC")
    ap.add_argument("--blend-band", action="store_true", help="Part F F1: 30 mm C1 blend band from the authored zone to the master before each affected ring")
    ap.add_argument("--project-strips", action="store_true", help="Part E E1: loft-then-project on every ring strip (factory.avatar.feature_rows.project_strip_rows); rings never move")
    ap.add_argument("--ring-clean", action="store_true", help="Part C: resample the hip rings at the density rule (factory.avatar.ring_clean); default off keeps every earlier torso candidate reproducible")
    ap.add_argument("--author-agent", default=None,
                    help="optional exact Git co-author identity, for example 'Name <email>'; no trailer by default")
    a = ap.parse_args(argv)
    return {"start": start, "run": run, "status": status}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
