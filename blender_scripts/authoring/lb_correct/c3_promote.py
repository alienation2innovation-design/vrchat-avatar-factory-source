"""C3 -- make the corrected master the current one.

Gary's instruction after the forensics was to fix at source and
unfreeze the PC master. This is the unfreezing, and it is done by
SUCCESSION rather than by overwriting.

`builds/_work/lord-beeruz/CURRENT-PC-MASTER.json` names which master
downstream stages read, what it supersedes, both files' sha256, and the
evidence that justified the change. `lb_unity.common.current_master`
resolves it; deleting the file reverts every downstream stage to the
frozen original in one step.

The frozen directories are still frozen. They are still hashed before
and after every stage by the same driver that runs this one. Nothing
here writes to them, and this stage REFUSES to promote a master that
has not passed `c2_verify` -- promoting an unverified master is exactly
how a defect reaches a headset.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring.lb_correct import common  # noqa: E402
from blender_scripts.authoring.lb_correct.c1_tpose import (  # noqa: E402
    OUT_BLEND)
from blender_scripts.authoring.lb_unity import common as unity  # noqa: E402


def main() -> None:
    started = time.time()
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    common.guard_output(out_dir / "c3_promote.json")

    corrected = out_dir / OUT_BLEND
    if not corrected.is_file():
        raise SystemExit(f"no corrected master at {corrected}; "
                         "run c1_tpose first")

    verify = out_dir / "c2_verify.json"
    if not verify.is_file():
        raise SystemExit(
            "REFUSED: c2_verify has not been run. A master nobody "
            "measured is a master nobody should build from.")
    verdict = json.loads(verify.read_text(encoding="utf-8"))
    if not verdict.get("ok"):
        raise SystemExit(
            "REFUSED: c2_verify did not pass: "
            + "; ".join(verdict.get("problems") or ["unknown"]))

    frozen = unity.FROZEN_FACE_BLEND
    record = {
        "schema": "af-pc-master-pointer/1",
        "current": corrected.relative_to(REPO_ROOT).as_posix(),
        "current_sha256": common.quest.sha256_file(corrected),
        "supersedes": frozen.relative_to(REPO_ROOT).as_posix(),
        "supersedes_sha256": common.quest.sha256_file(frozen),
        "promoted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                      time.gmtime()),
        "reason":
            "The frozen master ships a modelled A-pose. Measured in "
            "Unity, its neutral pose puts the upper arm 57.194 deg "
            "from horizontal with 0.527 of the twist range already "
            "spent, because AvatarBuilder.BuildHumanAvatar takes the "
            "supplied rest pose as the muscle reference and runs no "
            "Enforce-T-Pose step. c1_tpose re-rests the rig to a "
            "T-pose and carries the mesh and all 61 shape keys with "
            "it.",
        "evidence": {
            "c1_tpose": "c1_tpose.json",
            "c2_verify": "c2_verify.json",
            "equivalence_worst_mm":
                verdict["equivalence"]["worst_mm"],
            "hand_forensics":
                "builds/_work/lord-beeruz/0.6.0-quest/"
                "q10_hand_forensics.json",
            "unity_rig_pose":
                "builds/_avatar/lord-zyvrax/"
                "assemble-android-report.json (rig_pose)",
        },
        "note":
            "The superseded master is NOT deleted and NOT modified. "
            "It remains frozen and hashed, because it is the record "
            "of what was published and worn. Delete this pointer to "
            "revert downstream stages to it.",
        "still_open": [
            "The Middle-Little web is NOT fixed by this promotion. It "
            "is a band of quads with corners on both digits, present "
            "in the frozen master, and separating it authors new "
            "surface -- a modelling decision, not a mechanical repair.",
            "Digit 1 still occupies Unity's Thumb slot despite sitting "
            "0.027 deg from parallel with the other three.",
        ],
    }

    pointer = unity.CURRENT_MASTER_POINTER
    common.guard_output(pointer)
    pointer.write_text(json.dumps(record, indent=2) + "\n",
                       encoding="utf-8")

    payload = dict(record)
    payload["stage"] = "c3_promote"
    payload["pointer"] = str(pointer)
    payload["wall_seconds"] = round(time.time() - started, 3)
    common.write_json(out_dir / "c3_promote.json", payload)
    common.announce({
        "stage": "c3_promote", "ok": True,
        "current": record["current"],
        "supersedes": record["supersedes"],
        "pointer": str(pointer),
    })


if __name__ == "__main__":
    main()
