"""Replay R1, family `mechanics`: the arm mechanics of the ACCEPTED neutral
candidate b328e382 (Gary 2026-09-28, "i approve appearance" -- neutral only).

    python -m tools.af.lord_z_replay_mechanics run [--timeout S]

  q0  `qa/wrist_pivot_audit.py` on the exact source: the rig's hand joint,
      the approved hand's own designed joint through its recorded placement,
      the skin-weight split and the elected wrist, per side
  m1  `limb/joint_relocate.py`: the hand bone translated onto the designed
      joint, the forearm/hand weight pair re-split there, the cuffs kept on
      their segment; the evaluated neutral surface PROVED unchanged
  m2  `limb/elbow_relocate.py` (when the bound family declares it): the elbow
      moved onto the contract's chord window on the UpperArm line, the
      UpperArm/LowerArm weight rule shifted with it; surface PROVED unchanged
  t1  `limb/twist_helpers.py` (when the bound family declares it): the
      runtime twist helpers of both arm segments and their skin split
      (factory/limbs/twist.py); the neutral surface PROVED unchanged; the
      aim declarations are written for the manifest -- the runtime drives them
  q1  `qa/scope_preservation.py`: nothing outside the scoped arms changed,
      in either direction, weights and shape keys included

Construction-grade certification only. The motion is proved on this exact
candidate's own Unity evidence (`tools.af.lord_z_replay_verify <this run>`),
never on another candidate's. Gary judges appearance; the neutral look is
the accepted one and the stage refuses if it moves.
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

ACTION = "replay-r1-mechanics"
SOURCE_ID = "replay-r1-accepted-b328e382"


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


def run(*, timeout=3600, repo_root=REPO_ROOT) -> dict:
    from tools import lb_qa
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    staging = R.REPLAY_ROOT / f"mechanics-{run_id}"
    if staging.exists():
        raise H.HandsError(f"{staging} exists")
    staging.mkdir(parents=True)
    op = f"lord-z-replay-r1-mechanics-{run_id}"
    job = build_job(staging, op, repo_root)
    (staging / "job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
    authority = lb_qa.require_lord_z_authority("lord_z_replay_mechanics",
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
        raise H.HandsError("the source %s no longer hashes as bound" % job["subject"]["path"])
    run = H.Runner(family, staging, code_dir, run_id, timeout, repo_root)
    S = lambda *p: staging.joinpath(*p).as_posix()                     # noqa: E731

    run.blender("q0_wrist_pivot_audit", {"subject": src.as_posix(),
                                         "out": S("q0_wrist_pivot_audit", "audit.json")},
                source_path=src)
    run.blender("m1_joint_relocate", {"subject": src.as_posix(), "out": S("m1_joint_relocate"),
                                      "audit": S("q0_wrist_pivot_audit", "audit.json")},
                source_path=src, check=H._refusals_in("joint_relocate.json"))

    last = S("m1_joint_relocate", "rigged.blend")
    if any(st["stage"] == "m2_elbow_relocate" for st in family["stages"]):
        run.blender("m2_elbow_relocate", {"subject": last, "out": S("m2_elbow_relocate")},
                    source_path=last, check=H._refusals_in("elbow_relocate.json"))
        last = S("m2_elbow_relocate", "rigged.blend")
    if any(st["stage"] == "t1_twist_helpers" for st in family["stages"]):
        run.blender("t1_twist_helpers", {"subject": last, "out": S("t1_twist_helpers")},
                    source_path=last, check=H._refusals_in("twist_helpers.json"))
        last = S("t1_twist_helpers", "rigged.blend")

    def _preserved(out_dir, _log):
        path = Path(out_dir) / "scope-preservation.json"
        if not path.is_file():
            return None, ["scope-preservation.json was not written"]
        doc = H._json(path)
        return {"verdict": doc["verdict"], "body": doc["body"], "objects": doc["objects"]}, \
            ([] if doc["verdict"] == "PRESERVED" else ["outside the scope: %s" % doc["body"]])

    run.blender("q1_scope_preservation", {"baseline": src.as_posix(),
                                          "candidate": last,
                                          "out": S("q1_scope_preservation", "scope-preservation.json")},
                source_path=last, check=_preserved)

    deliverable = Path(last)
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
               "recipe_replay": {"source_guard": {"before": before, "after": after}, "families": [fam_record]},
               "not_a_verdict": "certifies what was executed; motion is proved on this candidate's own Unity evidence"}
    (staging / "receipt.json").write_text(json.dumps(receipt, indent=2, default=str), encoding="utf-8")
    postflight = lb_qa.source_postflight(job, started)
    upstream = family.get("upstream") or {}
    result = {"staging": staging.as_posix(), "operation_id": op, "halted": run.halted,
              "candidate": fam_record["deliverable"], "source_postflight": postflight,
              "upstream": upstream,
              "stages": [{"stage": r["stage"], "role": r["role"], "stage_outcome": r["stage_outcome"],
                          "problems": (r["report"] or {}).get("problems")} for r in run.records]}
    (staging / "result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--timeout", type=int, default=3600)
    a = ap.parse_args(argv)
    result = run(timeout=a.timeout)
    print(json.dumps(result, indent=2, default=str))
    return 0 if (result["halted"] is None and result["source_postflight"]["verdict"] == "PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
