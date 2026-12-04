"""Launch the face interior/lid PROBE (read-only) or the face-finish STAGE (writes a fresh candidate) with current authority.

    python -m tools.af.facial_finish_dev probe --source <candidate.blend> --spec <spec.json> --out <new run dir>

Same protocol as `tools/af/arm_chain_dev.py`: the source sha256 must equal the spec's, an OPEN Lord Z writer iteration bound to that source must equal the
spec's `writer_iteration`, memory headroom is admitted, `authorization.json` binds iteration/source/spec, the stage runs through
`tools.af.lord_z_replay.run_cli_stage` (capacity-1 lease, attestation), and the writer is re-checked afterwards so a stale writer cannot become a result.
The probe opens the blend read-only and never saves one; this host side additionally requires the report to say PROBE_OK before it returns 0.

SPEC (json): {"source_sha256", "writer_iteration", "body_object", "eye_objects": {"Left","Right"}, "eye_bones": {"Left","Right"}}.
Every name is declared, never discovered; the probe refuses a missing or ambiguous one.

    python -m tools.af.facial_finish_dev stage --source <candidate.blend> --spec <stage-spec.json> --probe <probe.json> --out <new run dir>

STAGE SPEC = the probe spec plus: "mode" (material_only | full), "probe_sha256", "mouth_face_indices_sha256", "material" {name, color[3], roughness} and, for full,
"params" {gap_mm, falloff_mm, max_move_mm, min_clear_mm}. The stage writes <out>/result/candidate.blend + candidate.json (write_stage_report: stage, `output` sha256) into a FRESH directory only; this helper then re-hashes the
candidate against the report, re-hashes the source (must be unchanged) and re-checks the writer, so a stale writer or a mutated source cannot become a result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROBE = REPO / "blender_scripts" / "qa" / "facial_interior_probe.py"
STAGE = REPO / "blender_scripts" / "authoring" / "face_finish" / "stage.py"
CHECKPOINT = REPO / "blender_scripts" / "qa" / "face_checkpoint.py"
FACE_VIEW = REPO / "blender_scripts" / "qa" / "face_interactive_view.py"
SPEC_KEYS = ("source_sha256", "writer_iteration", "body_object", "eye_objects", "eye_bones")
STAGE_KEYS = ("mode", "probe_sha256", "mouth_face_indices_sha256", "material")
PARAM_KEYS = ("gap_mm", "falloff_mm", "max_move_mm", "min_clear_mm")


def validate_stage_spec(spec: dict) -> dict:
    validate_spec(spec)
    missing = [k for k in STAGE_KEYS if k not in spec]
    if missing:
        raise ValueError("stage spec is missing: " + ", ".join(missing))
    if spec["mode"] not in ("material_only", "full"):
        raise ValueError("mode must be material_only or full")
    for k in ("probe_sha256", "mouth_face_indices_sha256"):
        if not isinstance(spec[k], str) or len(spec[k]) != 64:
            raise ValueError("%s must be a full sha256" % k)
    m = spec["material"]
    if not isinstance(m, dict) or not m.get("name") or len(m.get("color") or ()) != 3 or not isinstance(m.get("roughness"), (int, float)):
        raise ValueError("material needs name, color[3], roughness")
    if spec["mode"] == "full":
        p = spec.get("params") or {}
        if any(not isinstance(p.get(k), (int, float)) or p[k] <= 0 for k in PARAM_KEYS):
            raise ValueError("full mode needs positive params: " + ", ".join(PARAM_KEYS))
    return spec


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_spec(spec: dict) -> dict:
    """Refuse a spec that does not declare every name the probe needs. Returns the spec."""
    missing = [k for k in SPEC_KEYS if k not in spec]
    if missing:
        raise ValueError("spec is missing: " + ", ".join(missing))
    for key in ("eye_objects", "eye_bones"):
        if not isinstance(spec[key], dict) or set(spec[key]) != {"Left", "Right"} or any(not isinstance(v, str) or not v for v in spec[key].values()):
            raise ValueError("spec.%s must name Left and Right explicitly" % key)
    if not isinstance(spec["body_object"], str) or not spec["body_object"]:
        raise ValueError("spec.body_object must be a name")
    if len(spec["source_sha256"]) != 64:
        raise ValueError("spec.source_sha256 must be a full sha256")
    return spec


def build_args(source: Path, spec: Path, out: Path, authorization: Path) -> list:
    return ["--source", str(Path(source).resolve()), "--spec", str(Path(spec).resolve()), "--out", str(Path(out).resolve()),
            "--authorization", str(Path(authorization).resolve())]


def authorization(writer: dict, source_sha: str, spec_sha: str) -> dict:
    return {"iteration_id": writer["iteration_id"], "source_sha256": source_sha, "spec_sha256": spec_sha, "mode": "READ_ONLY_PROBE", "writer": writer}


def probe(source: Path, spec_path: Path, out: Path, *, run=None, require_open=None, headroom=None, admit=None) -> int:
    """Injectable collaborators keep this testable; the defaults are the real ones (arm_chain_dev's)."""
    if require_open is None:
        from factory.chronicle.iteration import require_open
    if headroom is None or admit is None:
        from tools.af.admitted_run import admission
        from tools.af.frontier import MEMORY_FLOOR_GIB, memory_headroom
        headroom = headroom or memory_headroom
        admit = admit or (lambda free: admission(free, MEMORY_FLOOR_GIB, .5))
    if run is None:
        from tools.af.lord_z_replay import run_cli_stage as run
    source, spec_path, out = Path(source), Path(spec_path), Path(out)
    if out.exists():
        raise FileExistsError(out)
    spec = validate_spec(json.loads(spec_path.read_text(encoding="utf-8")))
    src_sha = sha256(source)
    if src_sha != spec["source_sha256"]:
        raise ValueError("Source hash mismatch")
    writer = require_open(REPO, "lord-z", expect={"source_sha256": src_sha})
    if writer["iteration_id"] != spec["writer_iteration"]:
        raise ValueError("Wrong writer iteration")
    ok, why = admit(headroom()["free_gib"])
    if not ok:
        raise RuntimeError(why)
    out.mkdir(parents=True, exist_ok=False)
    auth = out / "authorization.json"
    auth.write_text(json.dumps(authorization(writer, src_sha, sha256(spec_path)), indent=2) + "\n")
    report = out / "probe.json"
    result = run(PROBE, build_args(source, spec_path, report, auth), out_dir=out / "run", stage="facial_interior_probe", run_id=out.name,
                 source_path=source, repo_root=REPO, timeout=600, launcher="tools/af/facial_finish_dev.py")
    result["resource_admission"] = why
    require_open(REPO, "lord-z", expect={"source_sha256": src_sha})            # a stale writer cannot become a successful result
    status = None
    if report.is_file():
        status = json.loads(report.read_text(encoding="utf-8")).get("status")
    result["report"] = report.as_posix()
    result["report_status"] = status
    (out / "launch.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if result["returncode"] == 0 and status != "PROBE_OK":
        return 3                                                               # exit 0 without a PROBE_OK report is not a pass
    return int(result["returncode"])


def stage(source: Path, spec_path: Path, probe_path: Path, out: Path, *, run=None, require_open=None, headroom=None, admit=None) -> int:
    if require_open is None:
        from factory.chronicle.iteration import require_open
    if headroom is None or admit is None:
        from tools.af.admitted_run import admission
        from tools.af.frontier import MEMORY_FLOOR_GIB, memory_headroom
        headroom = headroom or memory_headroom
        admit = admit or (lambda free: admission(free, MEMORY_FLOOR_GIB, .5))
    if run is None:
        from tools.af.lord_z_replay import run_cli_stage as run
    source, spec_path, probe_path, out = Path(source), Path(spec_path), Path(probe_path), Path(out)
    if out.exists():
        raise FileExistsError(out)
    spec = validate_stage_spec(json.loads(spec_path.read_text(encoding="utf-8")))
    src_sha = sha256(source)
    if src_sha != spec["source_sha256"]:
        raise ValueError("Source hash mismatch")
    if sha256(probe_path) != spec["probe_sha256"]:
        raise ValueError("Probe report hash mismatch")
    probe_doc = json.loads(probe_path.read_text(encoding="utf-8"))
    if probe_doc.get("status") != "PROBE_OK" or probe_doc["source"]["sha256"] != src_sha:
        raise ValueError("probe report is not a PROBE_OK of this source")
    writer = require_open(REPO, "lord-z", expect={"source_sha256": src_sha})
    if writer["iteration_id"] != spec["writer_iteration"]:
        raise ValueError("Wrong writer iteration")
    ok, why = admit(headroom()["free_gib"])
    if not ok:
        raise RuntimeError(why)
    out.mkdir(parents=True, exist_ok=False)
    auth = out / "authorization.json"
    auth.write_text(json.dumps(dict(authorization(writer, src_sha, sha256(spec_path)), mode="STAGE_" + spec["mode"].upper()), indent=2) + chr(10))
    result_dir = out / "result"
    args = ["--source", str(source.resolve()), "--spec", str(spec_path.resolve()), "--probe", str(probe_path.resolve()), "--out", str(result_dir.resolve()),
            "--authorization", str(auth.resolve())]
    result = run(STAGE, args, out_dir=out / "run", stage="face_finish_stage", run_id=out.name, source_path=source, repo_root=REPO, timeout=1200,
                 launcher="tools/af/facial_finish_dev.py")
    result["resource_admission"] = why
    require_open(REPO, "lord-z", expect={"source_sha256": src_sha})
    verdict = {"report_status": None, "candidate_sha_matches_report": False, "source_unchanged": sha256(source) == src_sha}
    report = result_dir / "candidate.json"                                       # write_stage_report's output, beside the blend
    cand = result_dir / "candidate.blend"
    if report.is_file() and cand.is_file():
        doc = json.loads(report.read_text(encoding="utf-8"))
        verdict["report_status"] = doc.get("status")
        verdict["candidate_sha_matches_report"] = (sha256(cand) == (doc.get("output") or {}).get("sha256") and doc.get("stage") == "face_finish" and doc["source"]["sha256"] == src_sha)
        verdict["saved_equals_checked"] = bool((doc.get("freeze") or {}).get("saved_equals_checked"))
        result["candidate"] = cand.as_posix()
        result["candidate_sha256"] = sha256(cand)
    result["verdict"] = verdict
    (out / "launch.json").write_text(json.dumps(result, indent=2) + chr(10))
    print(json.dumps(result, indent=2))
    good = verdict["report_status"] == "STAGE_OK" and verdict["candidate_sha_matches_report"] and verdict["source_unchanged"] and verdict.get("saved_equals_checked")
    if result["returncode"] == 0 and not good:
        return 3                                                               # exit 0 without a verified fresh candidate is not a pass
    return int(result["returncode"])


def verify_parent(report_path: Path, source: Path, writer_iteration: str) -> dict:
    """The ONLY way a source other than the writer-bound original is accepted: a verified face_finish candidate whose own chain is intact.

    Required: the report is `face_finish` STAGE_OK; its `output.sha256` equals the checkpoint source's sha256; its authorization (the stage run's `authorization.json`, two levels up from
    candidate.json) binds the same parent source, spec hash and writer iteration. Returns the parent record to store; the caller then requires the OPEN writer to be bound to the PARENT source.
    """
    report_path = Path(report_path)
    doc = json.loads(report_path.read_text(encoding="utf-8"))
    if doc.get("stage") != "face_finish" or doc.get("status") != "STAGE_OK":
        raise ValueError("parent report is not a face_finish STAGE_OK report")
    if (doc.get("output") or {}).get("sha256") != sha256(source):
        raise ValueError("parent report's output hash is not the checkpoint source")
    auth_path = report_path.parent.parent / "authorization.json"
    if not auth_path.is_file():
        raise ValueError("the face_finish run's authorization.json is missing: producer chain broken")
    auth = json.loads(auth_path.read_text(encoding="utf-8"))
    parent_source = doc["source"]["sha256"]
    if auth.get("source_sha256") != parent_source or auth.get("spec_sha256") != doc.get("spec_sha256") or auth.get("iteration_id") != writer_iteration:
        raise ValueError("the face_finish authorization does not bind this parent source / spec / writer iteration")
    return {"kind": "face_finish_candidate", "parent_source_sha256": parent_source, "candidate_sha256": sha256(source), "report": report_path.as_posix(),
            "report_sha256": sha256(report_path), "stage_spec_sha256": doc.get("spec_sha256"), "probe_sha256": doc.get("probe_sha256"), "mode": doc.get("mode"),
            "approval": doc.get("approval")}


def checkpoint(source: Path, spec_path: Path, out: Path, *, parent_report=None, run=None, require_open=None, headroom=None, admit=None) -> int:
    """Produce a fresh FACE REVIEW blend (review-only, not a candidate) from `source`; the source is only opened and its hash must be unchanged afterwards.

    `source` is the writer-bound original directly, or (with `parent_report`) a face_finish candidate whose verified chain leads to the writer-bound original. Authority is never weakened:
    the open writer must be bound to the ORIGINAL either way.
    """
    if require_open is None:
        from factory.chronicle.iteration import require_open
    if headroom is None or admit is None:
        from tools.af.admitted_run import admission
        from tools.af.frontier import MEMORY_FLOOR_GIB, memory_headroom
        headroom = headroom or memory_headroom
        admit = admit or (lambda free: admission(free, MEMORY_FLOOR_GIB, .5))
    if run is None:
        from tools.af.lord_z_replay import run_cli_stage as run
    source, spec_path, out = Path(source), Path(spec_path), Path(out)
    if out.exists():
        raise FileExistsError(out)
    spec = validate_spec(json.loads(spec_path.read_text(encoding="utf-8")))
    src_sha = sha256(source)
    if src_sha != spec["source_sha256"]:
        raise ValueError("Source hash mismatch")
    parent = verify_parent(Path(parent_report), source, spec["writer_iteration"]) if parent_report else None
    bound = parent["parent_source_sha256"] if parent else src_sha
    attr = spec.get("attribution")
    if attr:
        probe_file = Path(attr["probe"])
        if sha256(probe_file) != attr.get("probe_sha256"):
            raise ValueError("attribution probe hash mismatch")
        probe_doc = json.loads(probe_file.read_text(encoding="utf-8"))
        if probe_doc.get("status") != "PROBE_OK" or probe_doc["source"]["sha256"] != bound:
            raise ValueError("attribution probe is not a PROBE_OK of the writer-bound original source")
    writer = require_open(REPO, "lord-z", expect={"source_sha256": bound})
    if writer["iteration_id"] != spec["writer_iteration"]:
        raise ValueError("Wrong writer iteration")
    ok, why = admit(headroom()["free_gib"])
    if not ok:
        raise RuntimeError(why)
    out.mkdir(parents=True, exist_ok=False)
    auth = out / "authorization.json"
    auth.write_text(json.dumps(dict(authorization(writer, src_sha, sha256(spec_path)), mode="FACE_REVIEW_CHECKPOINT", parent=parent), indent=2) + chr(10))
    result_dir = out / "result"
    args = ["--source", str(source.resolve()), "--spec", str(spec_path.resolve()), "--out", str(result_dir.resolve()), "--authorization", str(auth.resolve())]
    result = run(CHECKPOINT, args, out_dir=out / "run", stage="face_checkpoint", run_id=out.name, source_path=source, repo_root=REPO, timeout=600,
                 launcher="tools/af/facial_finish_dev.py")
    result["resource_admission"] = why
    require_open(REPO, "lord-z", expect={"source_sha256": bound})
    blend = result_dir / "face-review.blend"
    side = result_dir / "face-review.checkpoint.json"
    verdict = {"source_unchanged": sha256(source) == src_sha, "review_blend_present": blend.is_file(), "sidecar_present": side.is_file(), "sidecar_binds_output": False, "sidecar_binds_source": False}
    if blend.is_file() and side.is_file():
        doc = json.loads(side.read_text(encoding="utf-8"))
        verdict["sidecar_binds_output"] = (doc.get("output") or {}).get("sha256") == sha256(blend)
        verdict["sidecar_binds_source"] = (doc.get("candidate") or {}).get("sha256") == src_sha and doc.get("kind") == "FACE_REVIEW_CHECKPOINT_NOT_A_CANDIDATE"
        verdict["parent_provenance_recorded"] = (doc.get("parent_provenance") or None) == parent
        result["review_blend"] = blend.as_posix()
        result["review_blend_sha256"] = sha256(blend)
    result["verdict"] = verdict
    (out / "launch.json").write_text(json.dumps(result, indent=2) + chr(10))
    print(json.dumps(result, indent=2))
    if result["returncode"] == 0 and not all(verdict.values()):
        return 3
    return int(result["returncode"])


def open_face(blend: Path, *, dry_run=False, run=None) -> int:
    """Open a face review checkpoint in the Blender GUI under the writer lease, with the FACE startup view (never open_interactive's elbow view)."""
    from tools.af import open_interactive as oi
    blend = Path(blend).resolve()
    rec = oi.check_checkpoint(blend)
    if rec.get("kind") != "FACE_REVIEW_CHECKPOINT_NOT_A_CANDIDATE":
        raise SystemExit("REFUSED: %s is not a face review checkpoint (kind %r)" % (blend.name, rec.get("kind")))
    from tools.lb_retopo import blender_exe
    cmd = [blender_exe(), str(blend), "--python", str(FACE_VIEW)]
    print("face review checkpoint: %s" % blend)
    print("  source candidate sha256 %s (the checkpoint itself is NOT a candidate)" % rec["candidate"]["sha256"][:16])
    print("  timeline: %s" % "; ".join("%d %s" % (t["frame"], t["label"]) for t in rec["timeline"]))
    print("  command: %s" % " ".join('"%s"' % c if " " in c else c for c in cmd))
    if dry_run:
        return 0
    import subprocess
    import time
    from factory.supervisor.lease import WriterLease
    run = run or subprocess.run
    before = sha256(blend)
    with WriterLease(REPO, holder="face_review_inspection:" + blend.name):
        started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        proc = run(cmd)
        ended = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    after = sha256(blend)
    entry = {"checkpoint": blend.name, "view": "face", "started_utc": started, "ended_utc": ended, "exit": proc.returncode, "sha256_before": before, "sha256_after": after,
             "modified_by_the_session": before != after}
    with open(blend.with_suffix(".inspections.jsonl"), "a", encoding="utf-8", newline="") as fh:
        fh.write(json.dumps(entry) + chr(10))
    print("session recorded: %s" % json.dumps(entry))
    return 0 if proc.returncode == 0 else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe", help="read-only interior/lid probe of a source blend")
    for name in ("source", "spec", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    c = sub.add_parser("checkpoint", help="make a fresh face REVIEW blend (not a candidate) from a source blend")
    for name in ("source", "spec", "out"):
        c.add_argument("--" + name, type=Path, required=True)
    c.add_argument("--parent-report", type=Path, default=None, help="candidate.json of the face_finish run that produced --source (required when --source is not the writer-bound original)")
    o = sub.add_parser("open-face", help="open a face review checkpoint in Blender (face startup view) under the writer lease")
    o.add_argument("blend", type=Path)
    o.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("stage", help="write a fresh face-finish candidate (material_only | full)")
    for name in ("source", "spec", "probe", "out"):
        s.add_argument("--" + name, type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "checkpoint":
        return checkpoint(a.source, a.spec, a.out, parent_report=a.parent_report)
    if a.cmd == "open-face":
        return open_face(a.blend, dry_run=a.dry_run)
    if a.cmd == "stage":
        return stage(a.source, a.spec, a.probe, a.out)
    return probe(a.source, a.spec, a.out)


if __name__ == "__main__":
    raise SystemExit(main())
