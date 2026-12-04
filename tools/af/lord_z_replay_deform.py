"""Replay R1, family `deform`: scoped deformation corrections applied to the
ACCEPTED neutral candidate e98e90a6 -- weights only, in a new immutable
namespace.

    python -m tools.af.lord_z_replay_deform run [--timeout S]

Gary accepted e98e90a6's neutral hand colour and hand/wrist appearance
(docs/r14/evidence/replay-r1/gary-neutral-acceptance-e98e90a6-2026-09-27.json);
Codex asked for scoped deformation corrections from it, weighting before any
surface change. The stage (`blender_scripts/authoring/arm/joint_weight_resplit.py`)
re-splits parent/child weight pairs across the elbow, wrist, thumb CMC and
finger PIP creases, chosen by what Unity's ACTUAL poses (the hand-plan-4
pose-transforms dump of e98e90a6, bound by sha256) do to the surface, and
refuses anything that moves the neutral mesh or makes any replayed pose worse.

Same gate and proof as `lord_z_replay_hands`: one writer iteration, a git
snapshot of the bound commit, a receipt, and the RECIPE_REPLAY postflight
(`tools.lb_qa.source_postflight`). It writes only
builds/_work/lord-z-replay-r1/deform-<run>/ and never promotes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.chronicle import iteration as LI  # noqa: E402
from factory.components import catalog  # noqa: E402
from tools.af import lord_z_replay as R  # noqa: E402
from tools.af import lord_z_replay_hands as H  # noqa: E402

ACTION = "replay-r1-deform"
SOURCE_ID = "replay-r1-accepted-e98e90a6"
#: the certified run the source came from: its digit rig is what the verify
#: chain's digit instrument reads
UPSTREAM_HANDS_RUN = "builds/_work/lord-z-replay-r1/hands-20260927T102415Z"


def build_job(staging: Path, operation_id: str, repo_root=REPO_ROOT) -> dict:
    from factory.avatar import project as P
    proj = P.load_project(repo_root, catalog.AVATAR_ID)
    src = P.source(proj, SOURCE_ID)
    job = {"schema": "af-lord-z-replay-job/1", "avatar_id": catalog.AVATAR_ID,
           "lineage_id": catalog.LINEAGE_ID, "candidate_lineage": R.CANDIDATE_LINEAGE,
           "action": ACTION, "operation_id": operation_id,
           "subject": {"path": src["path"], "sha256": src["sha256"]},
           "repo_root": str(repo_root), "staging": str(staging),
           "receipt": str(staging / "receipt.json")}
    return LI.stamp_work(repo_root, job)


def run(*, timeout=7200, repo_root=REPO_ROOT) -> dict:
    from tools import lb_qa
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    staging = R.REPLAY_ROOT / f"deform-{run_id}"
    if staging.exists():
        raise H.HandsError(f"{staging} exists")
    staging.mkdir(parents=True)
    op = f"lord-z-replay-r1-deform-{run_id}"
    job = build_job(staging, op, repo_root)
    (staging / "job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
    authority = lb_qa.require_lord_z_authority("lord_z_replay_deform",
                                               ["--job", str(staging / "job.json")], repo_root)
    started = time.time()
    family = job["acceptance"]["recipe"]["families"][0]
    clean = H.require_clean(family, repo_root)
    code_dir = staging / "_code" / family["family"]
    R.snapshot_code(family, code_dir, repo_root)
    src = Path(repo_root) / job["subject"]["path"]
    src_sha = job["subject"]["sha256"]
    before = R.sha256_file(src)
    if before != src_sha:
        raise H.HandsError("the source %s hashes %s, not the bound %s" % (src, before[:12], src_sha[:12]))
    run = H.Runner(family, staging, code_dir, run_id, timeout, repo_root)
    S = lambda *p: staging.joinpath(*p).as_posix()                     # noqa: E731

    # weights only: elbow, wrist, thumb CMC and finger PIP pairs, chosen by
    # Unity's actual poses; refuses any neutral change or any worse pose
    run.blender("d1_joint_weight_resplit", {"subject": src.as_posix(), "out": S("d1_joint_weight_resplit")},
                source_path=src, check=H._refusals_in("joint_weight_resplit.json"))

    deliverable = staging / "d1_joint_weight_resplit" / family["deliverable"]
    after = R.sha256_file(src)
    fam_record = {"family": family["family"], "code_commit": family["code_commit"],
                  "clean_paths": clean, "input": {"path": src.as_posix(), "sha256": src_sha},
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
              "upstream": {"hands_run": UPSTREAM_HANDS_RUN,
                           "digit_rig": UPSTREAM_HANDS_RUN + "/h9_digit_rig/digit_rig.json",
                           "source": {"path": job["subject"]["path"], "sha256": src_sha}},
              "stages": [{"stage": r["stage"], "role": r["role"], "stage_outcome": r["stage_outcome"],
                          "problems": (r["report"] or {}).get("problems")} for r in run.records]}
    (staging / "result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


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
