"""Replay R1, family `arms_hands`: the hand-production recipe executed on the
certified replay face, with the elbow joint placement Gary kept.

    python -m tools.af.lord_z_replay_hands run [--timeout S]

One launch, one writer iteration, one RECIPE_REPLAY postflight -- the same
gate and the same fidelity proof as the Sept 8 families
(`tools/af/lord_z_replay.py`), for the steps of
`contracts/recipes/hand-production.json`:

  elbow   master->face head registration, arm centreline probe, landmarks
          (factory/qa/armlandmarks), the elbow joint correction
  wrist   the component wrist sweep, then the body connector per side at
          the MEASURED station
  hands   the P-8k rest form per side (recovered laneA method), the bulk
          scale (hand_scale_probe, geometric mean of the two sides),
          fan-annulus attach Left, the Right connector re-extracted from
          the Left-attached body, attach Right
  rig     hand4-a -> attached-hand registration per side, the five-digit
          rig (crease windows + phalanx template rev 2), weight smoothing,
          hand/forearm region repair

Method parameters are the package's (bound, checked by the postflight);
paths and MEASURED values are rebinding keys, and every measured value is
recorded beside the stage with the report it was read from. The stage code
is a git snapshot of the bound commit; the `factory` packages a stage
imports load from the working tree, so the launch refuses unless those
paths equal the commit.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.chronicle import iteration as LI  # noqa: E402
from factory.components import catalog  # noqa: E402
from tools.af import lord_z_replay as R  # noqa: E402

ACTION = "replay-r1-hands"
FACE_SOURCE_ID = "replay-r1-face"


class HandsError(SystemExit):
    """The family cannot proceed honestly."""


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_job(staging: Path, operation_id: str, repo_root=REPO_ROOT) -> dict:
    from factory.avatar import project as P
    proj = P.load_project(repo_root, catalog.AVATAR_ID)
    face = P.source(proj, FACE_SOURCE_ID)
    job = {"schema": "af-lord-z-replay-job/1", "avatar_id": catalog.AVATAR_ID,
           "lineage_id": catalog.LINEAGE_ID, "candidate_lineage": R.CANDIDATE_LINEAGE,
           "action": ACTION, "operation_id": operation_id,
           "subject": {"path": face["path"], "sha256": face["sha256"]},
           "repo_root": str(repo_root), "staging": str(staging),
           "receipt": str(staging / "receipt.json")}
    return LI.stamp_work(repo_root, job)


def require_clean(family: dict, repo_root=REPO_ROOT) -> dict:
    """The host packages a stage imports must be the bound commit's bytes."""
    paths = family.get("clean_paths") or []
    proc = subprocess.run(["git", "diff", "--quiet", family["code_commit"], "--", *paths],
                          cwd=repo_root)
    if proc.returncode != 0:
        dirty = subprocess.run(["git", "diff", "--name-only", family["code_commit"], "--", *paths],
                               cwd=repo_root, capture_output=True, text=True).stdout.split()
        raise HandsError("the working tree differs from %s in %s; a stage would import code "
                         "that is not the bound commit's" % (family["code_commit"][:12], dirty))
    return {"paths": paths, "equal_to": family["code_commit"]}


class Runner:
    """Runs the family's stages in order, writing one job file per stage."""

    def __init__(self, family, staging, code_dir, run_id, timeout, repo_root=REPO_ROOT,
                 stage_fn=None):
        self.family, self.staging, self.code = family, Path(staging), Path(code_dir)
        self.run_id, self.timeout, self.repo = run_id, timeout, Path(repo_root)
        # the Blender stage launcher; `R.run_cli_stage` unless a caller (the
        # generic region_family runner) supplies its own labelled one
        self.stage_fn = stage_fn or R.run_cli_stage
        self.bound = {s["stage"]: s for s in family["stages"]}
        self.records, self.halted = [], None

    def params(self, stage):
        return dict(self.bound[stage]["params"])

    def _job(self, stage, args, measured):
        job = {"stage": stage, "script": self.bound[stage].get("script"), **args}
        path = self.staging / "_jobs" / f"{stage}.job.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(job, indent=2), encoding="utf-8")
        return {"path": path.as_posix(), "sha256": R.sha256_file(path)}, measured

    def _record(self, stage, job, outcome, rc, log, measured, report):
        rec = {"stage": stage, "role": self.bound[stage]["role"], "job": job,
               "stage_outcome": outcome, "stage_returncode": rc, "log": log,
               "measured_args": measured or {}, "report": report}
        self.records.append(rec)
        if outcome != "PASS" and self.bound[stage]["role"] == "production" and not self.halted:
            self.halted = "production stage %s is %s" % (stage, outcome)
        return rec

    def blender(self, stage, extra_args, *, measured=None, source_path=None, check=None):
        """Run a bound Blender stage: bound params + run args, lease, attest."""
        if self.halted:
            return None
        args = {**self.params(stage), **extra_args}
        job, measured = self._job(stage, args, measured)
        argv = []
        for k, v in args.items():
            argv += ["--" + k, str(v)]
        script = self.code / self.bound[stage]["script"]
        out_dir = self.staging / stage
        res = self.stage_fn(script, argv, out_dir=out_dir, stage=stage, run_id=self.run_id,
                            source_path=source_path, timeout=self.timeout, repo_root=self.repo)
        log_text = Path(res["log"]).read_text(encoding="utf-8", errors="replace")
        report, problems = (check(out_dir, log_text) if check else (None, []))
        outcome = "PASS" if res["returncode"] == 0 and not problems else "FAIL"
        if res["transaction_attestation"] != "PASS":
            outcome = "FAIL"
            problems.append("transaction attestation %s" % res["transaction_attestation"])
        return self._record(stage, job, outcome, res["returncode"], res["log"], measured,
                            {"summary": report, "problems": problems})

    def host(self, stage, fn, extra_args, *, measured=None):
        if self.halted:
            return None
        args = {**self.params(stage), **extra_args}
        job, measured = self._job(stage, args, measured)
        try:
            summary = fn(**{k.replace("-", "_"): v for k, v in args.items()})
            outcome, problems = "PASS", []
        except Exception as exc:                       # the stage's own refusal, recorded
            summary, outcome, problems = None, "FAIL", [str(exc)]
        return self._record(stage, job, outcome, 0 if outcome == "PASS" else 1, None, measured,
                            {"summary": summary, "problems": problems})


def _refusals_in(name, key="refusals"):
    def check(out_dir, _log):
        path = Path(out_dir) / name
        if not path.is_file():
            return None, ["%s was not written" % name]
        doc = _json(path)
        bad = doc.get(key) or []
        return {key: bad}, [str(b) for b in bad]
    return check


def _sentinel(text):
    def check(_out, log):
        return None, ([] if text in log else ["the stage never printed %s" % text])
    return check


def run(*, timeout=7200, repo_root=REPO_ROOT) -> dict:
    from tools import lb_qa
    from factory.qa import armlandmarks as AL
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    staging = R.REPLAY_ROOT / f"hands-{run_id}"
    if staging.exists():
        raise HandsError(f"{staging} exists")
    staging.mkdir(parents=True)
    op = f"lord-z-replay-r1-hands-{run_id}"
    job = build_job(staging, op, repo_root)
    (staging / "job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
    authority = lb_qa.require_lord_z_authority("lord_z_replay_hands",
                                               ["--job", str(staging / "job.json")], repo_root)
    started = time.time()
    family = job["acceptance"]["recipe"]["families"][0]
    clean = require_clean(family, repo_root)
    code_dir = staging / "_code" / family["family"]
    R.snapshot_code(family, code_dir, repo_root)
    face = Path(repo_root) / job["subject"]["path"]
    face_sha = job["subject"]["sha256"]
    before = R.sha256_file(face)
    run = Runner(family, staging, code_dir, run_id, timeout, repo_root)
    S = lambda *p: staging.joinpath(*p).as_posix()                     # noqa: E731

    # --- elbow ------------------------------------------------------------------
    run.blender("a1_head_registration", {"candidate": face.as_posix(),
                                         "out": S("a1_head_registration", "registration.json")})
    run.blender("a2_arm_centreline", {"registration": S("a1_head_registration", "registration.json"),
                                      "out": S("a2_arm_centreline", "centreline.json")})
    run.host("a3_arm_landmarks",
             lambda centreline, out: _write_landmarks(AL, centreline, out),
             {"centreline": S("a2_arm_centreline", "centreline.json"),
              "out": S("a3_arm_landmarks", "landmarks.json")})
    run.blender("a4_elbow_correction", {"subject": face.as_posix(), "out": S("a4_elbow_correction"),
                                        "landmarks": S("a3_arm_landmarks", "landmarks.json"),
                                        "centreline": S("a2_arm_centreline", "centreline.json")},
                source_path=face, check=_refusals_in("arm_joint_correction.json"))
    # the a4 correction leaves the UpperArm/LowerArm split rough vertex to
    # vertex (1-ring deviation 0.076 vs 0.015 on Sept 8); every face that newly
    # flips at flex 90/120 holds one of those outliers (diagnosis-16e0b1eb)
    run.blender("a5_elbow_weight_smooth", {"subject": S("a4_elbow_correction", "rigged.blend"),
                                           "out": S("a5_elbow_weight_smooth")},
                source_path=S("a4_elbow_correction", "rigged.blend"),
                check=_refusals_in("elbow_weight_smooth.json"))
    elbow = S("a5_elbow_weight_smooth", "rigged.blend")

    # --- wrist ------------------------------------------------------------------
    run.blender("h1_wrist_sweep", {"subject": elbow, "out": S("h1_wrist_sweep", "sweep.json")},
                source_path=elbow)
    station = {}
    if not run.halted:
        sw = _json(S("h1_wrist_sweep", "sweep.json"))
        station = {s: sw["sides"][s]["narrowest_single_ring"]["station_m"] for s in ("Left", "Right")}
    run.blender("h2_connector_left", {"subject": elbow, "out": S("h2_connector_left"),
                                      "station": station.get("Left")},
                measured={"station": {"value": station.get("Left"),
                                      "from": "h1_wrist_sweep/sweep.json sides.Left.narrowest_single_ring"}},
                source_path=elbow, check=_refusals_in("extraction.json"))

    # the Right connector ON THE SAME BODY, for measurement only: the bulk scale
    # compares each side's part with that side's OLD hand, and the Right old hand
    # is only reachable through a Right connector. (Attempt 2 handed the probe the
    # Left connector for both sides: bulk 0.950 instead of 0.991.) The Right that
    # is ATTACHED to is still re-extracted from the Left-attached body, below.
    run.blender("h2_connector_right_measure", {"subject": elbow, "out": S("h2_connector_right_measure"),
                                               "station": station.get("Right")},
                measured={"station": {"value": station.get("Right"),
                                      "from": "h1_wrist_sweep/sweep.json sides.Right.narrowest_single_ring"}},
                source_path=elbow, check=_refusals_in("extraction.json"))

    # --- hands: rest forms, scale ------------------------------------------------
    for side in ("left", "right"):
        run.blender("h3_rest_form_" + side, {"out": S("h3_rest_form_" + side)},
                    check=_refusals_in("rest-form.json"))
    bulk = {}
    for side in ("left", "right"):
        run.blender("h4_scale_" + side, {
            "blend": S("h3_rest_form_" + side, "rest-form.blend"), "body": elbow,
            "conn_left": S("h2_connector_left", "connector.json"),
            "conn_right": S("h2_connector_right_measure", "connector.json"),
            "out": S("h4_scale_" + side)},
            source_path=S("h3_rest_form_" + side, "rest-form.blend"),
            check=_sentinel("HAND_SCALE_PROBE_OK"))
        if not run.halted:
            bulk[side] = _json(S("h4_scale_" + side, "scale.json"))["sides"][side]["candidates"]["bulk"]["mm_per_unit"]
    scale = math.sqrt(bulk["left"] * bulk["right"]) / 1000.0 if len(bulk) == 2 else None
    scale_from = {"value": scale, "from": "geometric mean of h4_scale_left/right bulk mm_per_unit / 1000",
                  "left_mm_per_unit": bulk.get("left"), "right_mm_per_unit": bulk.get("right")}

    # --- attach ------------------------------------------------------------------
    run.blender("h5_attach_left", {"socket": S("h2_connector_left", "socket.blend"),
                                   "connector": S("h2_connector_left", "connector.json"),
                                   "part": S("h3_rest_form_left", "rest-form.blend"),
                                   "original": elbow, "scale": scale, "out": S("h5_attach_left")},
                measured={"scale": scale_from}, check=_refusals_in("attach.json"))
    left_attached = S("h5_attach_left", "attached.blend")
    run.blender("h6_connector_right", {"subject": left_attached, "out": S("h6_connector_right"),
                                       "station": station.get("Right")},
                measured={"station": {"value": station.get("Right"),
                                      "from": "h1_wrist_sweep/sweep.json sides.Right.narrowest_single_ring"}},
                source_path=left_attached, check=_refusals_in("extraction.json"))
    run.blender("h7_attach_right", {"socket": S("h6_connector_right", "socket.blend"),
                                    "connector": S("h6_connector_right", "connector.json"),
                                    "part": S("h3_rest_form_right", "rest-form.blend"),
                                    "original": elbow, "scale": scale, "out": S("h7_attach_right")},
                measured={"scale": scale_from}, check=_refusals_in("attach.json"))
    both = S("h7_attach_right", "attached.blend")

    # --- rig and weights -----------------------------------------------------------
    # the source is fitted to the COMPLETE rest-form part and composed with the
    # attach's own part -> body matrix: once the hand is placed by its anatomy
    # the attached hand alone is a partial target (its wrist is trimmed)
    for side, conn, att in (("Left", S("h2_connector_left", "connector.json"), S("h5_attach_left", "attach.json")),
                            ("Right", S("h6_connector_right", "connector.json"), S("h7_attach_right", "attach.json"))):
        run.blender("h8_registration_" + side.lower(), {
            "subject": both, "connector": conn,
            "part": S("h3_rest_form_" + side.lower(), "rest-form.blend"), "attach": att,
            "out": S("h8_registration_" + side.lower(), "registration.json")},
            source_path=both)
    run.blender("h9_digit_rig", {
        "subject": both, "left": S("h2_connector_left", "connector.json"),
        "right": S("h6_connector_right", "connector.json"), "out": S("h9_digit_rig"),
        "source-affine-left": S("h8_registration_left", "registration.json"),
        "source-affine-right": S("h8_registration_right", "registration.json")},
        source_path=both, check=_sentinel("<<<DIGIT_RIG_OK>>>"))
    run.blender("h10_weight_smooth", {"subject": S("h9_digit_rig", "rigged.blend"),
                                      "rig": S("h9_digit_rig", "digit_rig.json"),
                                      "out": S("h10_weight_smooth")},
                source_path=S("h9_digit_rig", "rigged.blend"),
                check=_refusals_in("weight_smooth.json"))
    run.blender("h11_region_repair", {"subject": S("h10_weight_smooth", "rigged.blend"),
                                      "out": S("h11_region_repair")},
                source_path=S("h10_weight_smooth", "rigged.blend"),
                check=_refusals_in("weight_region_repair.json"))

    # Gary (2026-09-27): "Besides one hand off color everything looks great."
    # The hand skin is matched to the ARM's lilac -- the Lab mean of the body
    # image at the arm faces, the hand's own texture contrast kept, claws
    # byte-identical. It replaces h12's whole-hand Sept 8 tone, which pushed
    # the hue AWAY from the arm (304 vs 290), and it runs BEFORE the junction
    # cross-fade so no later whole-hand transform re-tints the junction.
    run.blender("h12_hand_skin_match", {"subject": S("h11_region_repair", "rigged.blend"),
                                        "out": S("h12_hand_skin_match")},
                source_path=S("h11_region_repair", "rigged.blend"),
                check=_refusals_in("hand_skin_match.json"))

    # sliver triangles read as faceting on the P-8k dorsum (52-53 per hand
    # against 0 on Sept 8); rotated where convex in 3D and UV, no vertex moves
    run.blender("h13_hand_sliver_flip", {"subject": S("h12_hand_skin_match", "rigged.blend"),
                                         "out": S("h13_hand_sliver_flip")},
                source_path=S("h12_hand_skin_match", "rigged.blend"),
                check=_refusals_in("hand_sliver_flip.json"))

    # h14_hand_junction_texture is NOT run: after h12's arm skin match the rim
    # is already continuous in colour (dense census, attempt 17), and the
    # cross-fade only raised the texture spread in its band above both
    # neighbours; its own guard refused (docs/r14/evidence/replay-r1/
    # junction-texture-unbound-after-skin-match.json)

    deliverable = staging / "h13_hand_sliver_flip" / family["deliverable"]
    after = R.sha256_file(face)
    fam_record = {"family": family["family"], "code_commit": family["code_commit"],
                  "clean_paths": clean, "input": {"path": face.as_posix(), "sha256": face_sha},
                  "stages": run.records, "halted": run.halted,
                  "deliverable": ({"path": deliverable.as_posix(), "sha256": R.sha256_file(deliverable)}
                                  if deliverable.is_file() and not run.halted else None)}
    receipt = {"schema": "af-lord-z-replay-receipt/1", "operation_id": op, "action": ACTION,
               "candidate_lineage": R.CANDIDATE_LINEAGE,
               "writer_iteration": authority.get("iteration_id") if authority else None,
               "candidate": fam_record["deliverable"],
               "recipe_replay": {"source_guard": {"before": before, "after": after},
                                 "families": [fam_record]},
               "not_a_verdict": "certifies what was executed and consumed; appearance and motion "
                                "in Unity are proved separately, and Gary judges appearance"}
    (staging / "receipt.json").write_text(json.dumps(receipt, indent=2, default=str), encoding="utf-8")
    postflight = lb_qa.source_postflight(job, started)
    result = {"staging": staging.as_posix(), "operation_id": op, "halted": run.halted,
              "candidate": fam_record["deliverable"], "source_postflight": postflight,
              "stages": [{"stage": r["stage"], "role": r["role"], "stage_outcome": r["stage_outcome"],
                          "problems": (r["report"] or {}).get("problems")} for r in run.records]}
    (staging / "result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def _write_landmarks(AL, centreline, out):
    doc = AL.produce(centreline)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return {s: {k: v["along_mm"] for k, v in doc[s].items()} for s in ("Left", "Right")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--timeout", type=int, default=7200)
    a = ap.parse_args(argv)
    result = run(timeout=a.timeout)
    print(json.dumps(result, indent=2, default=str))
    return 0 if (result["halted"] is None and result["source_postflight"]["verdict"] == "PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
