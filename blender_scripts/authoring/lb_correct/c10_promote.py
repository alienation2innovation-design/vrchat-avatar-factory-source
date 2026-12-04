"""C10 -- promote the repaired successor, and keep the whole chain.

`c3_promote` replaced one pointer with another. That was right for a
single correction and it is not enough now: there are three masters in
play -- the frozen original that was published and worn, the T-posed
one that was published and worn and turned out to carry a spike, and
the repaired one -- and "which is current" no longer tells anybody how
they relate.

So the pointer gains a `chain`: every promotion in order, each with
its own sha256, its reason and its evidence. Rolling back a wave means
rewriting one file to the previous link; rolling back everything still
means deleting the file, and `current_master()` still falls back to
the frozen original.

REFUSES without `c9_verify`, and refuses if `c9_verify` says the
successor still fails a gate that the build it supersedes passed. A
correction is allowed to leave a known problem open -- the reach is
open until Gary measures himself -- but it is not allowed to make
something worse and be promoted anyway.

NOTHING FROZEN IS TOUCHED. Both superseded masters stay on disk,
unmodified, because they are the record of what was worn and the
negative control every gate in `factory.qa.zyvrax_gates` has to keep
failing on.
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
from blender_scripts.authoring.lb_unity import common as unity  # noqa: E402

DEFAULT_BLEND = "lord-zyvrax-1.0.0-pc-repaired.blend"

#: Gates the successor is allowed to still fail, because fixing them
#: is a different wave with a different input. Anything else failing
#: on the successor that passed on its predecessor is a regression and
#: this stage refuses.
KNOWN_OPEN = {
    "reach_ratio": "waiting on Gary's five tape measurements",
    "elbow_fraction":
        "the elbow sits at 0.406 of the arm chain. Moving it is part "
        "of the reach rebalance and needs the same measurements",
    "min_reach":
        "the two arm segments differ by 0.188 of the chain, so the "
        "wrist cannot come within 81mm of the shoulder. Same wave as "
        "the reach rebalance",
}


def main() -> None:
    started = time.time()
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    common.guard_output(out_dir / "c10_promote.json")

    successor = Path(job.get("successor", out_dir / DEFAULT_BLEND))
    if not successor.is_absolute():
        successor = REPO_ROOT / successor
    if not successor.is_file():
        raise SystemExit(f"no successor master at {successor}")

    reason = str(job.get("reason") or "").strip()
    if not reason:
        raise SystemExit(
            "REFUSED: no promotion reason. The pointer exists to say why "
            "the current master is current; promoting without a reason "
            "makes the chain unreadable and the rollback unjustifiable. "
            "Pass --set reason=\"...\".")

    verify = out_dir / "c9_verify.json"
    if not verify.is_file():
        raise SystemExit(
            "REFUSED: c9_verify has not been run. A master nobody "
            "measured is a master nobody should build from.")
    verdict = json.loads(verify.read_text(encoding="utf-8"))
    results = verdict.get("results", {})
    successor_tag = job.get("successor_tag", "pc_repaired")
    predecessor_tag = job.get("predecessor_tag",
                              "pc_corrected_published")
    if successor_tag not in results:
        raise SystemExit(
            f"REFUSED: c9_verify did not measure {successor_tag}")

    new = results[successor_tag]["gates"]
    old = results.get(predecessor_tag, {}).get("gates", {})

    still_failing = sorted(
        name for name, row in new.items() if row["status"] == "FAIL")
    unexpected = [name for name in still_failing
                  if name not in KNOWN_OPEN]
    regressions = [
        name for name, row in new.items()
        if row["status"] == "FAIL"
        and old.get(name, {}).get("status") == "PASS"]

    if unexpected:
        raise SystemExit(
            "REFUSED: the successor fails gates nobody signed off as "
            f"open: {unexpected}")
    if regressions:
        raise SystemExit(
            "REFUSED: the successor fails gates its predecessor "
            f"passed: {regressions}")

    pointer = unity.CURRENT_MASTER_POINTER
    previous = None
    if pointer.is_file():
        previous = json.loads(pointer.read_text(encoding="utf-8"))

    chain = list(previous.get("chain", [])) if previous else []
    if previous and not chain:
        # The first pointer predates the chain; fold it in so no link
        # is lost when the format grows.
        chain.append({
            "master": previous["current"],
            "sha256": previous["current_sha256"],
            "supersedes": previous.get("supersedes"),
            "promoted_utc": previous.get("promoted_utc"),
            "reason": previous.get("reason"),
        })

    fixed = sorted(
        name for name, row in new.items()
        if row["status"] == "PASS"
        and old.get(name, {}).get("status") == "FAIL")

    entry = {
        "master": successor.relative_to(REPO_ROOT).as_posix(),
        "sha256": common.quest.sha256_file(successor),
        "supersedes": (previous or {}).get(
            "current",
            unity.FROZEN_FACE_BLEND.relative_to(REPO_ROOT).as_posix()),
        "promoted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                      time.gmtime()),
        # A PROMOTION STATES ITS OWN REASON. This was a hardcoded
        # paragraph describing the v19908 weight fix, so every later
        # promotion would have recorded that wave's reason for its own
        # work -- the pointer's whole purpose is to say WHY the current
        # master is current, and a constant cannot. It is now required
        # from the job and refused when absent, because a promotion
        # nobody can explain is one nobody can roll back with confidence.
        "reason": reason,
        "gates_fixed": fixed,
        "gates_still_open": {name: KNOWN_OPEN[name]
                             for name in still_failing},
        "evidence": {
            "c4_hand_pose_probe": "c4_hand_pose_probe.json",
            "c5_hand_repair": "c5_hand_repair.json",
            "c6_eye_probe": "c6_eye_probe.json",
            "c7_eye_rest": "c7_eye_rest.json",
            "c8_tpose_repaired": "c8_tpose_repaired.json",
            "c9_verify": "c9_verify.json",
            "pipeline_probe":
                "builds/_work/lord-beeruz/0.6.0-quest/"
                "q11_protect_probe.json",
        },
    }
    chain.append(entry)

    record = {
        "schema": "af-pc-master-pointer/2",
        "current": entry["master"],
        "current_sha256": entry["sha256"],
        "supersedes": entry["supersedes"],
        "supersedes_sha256": (previous or {}).get(
            "current_sha256",
            common.quest.sha256_file(unity.FROZEN_FACE_BLEND)),
        "promoted_utc": entry["promoted_utc"],
        "reason": entry["reason"],
        "chain": chain,
        "evidence": entry["evidence"],
        "note":
            "Every superseded master is kept, unmodified. They are "
            "the record of what was published and worn, and they are "
            "the builds the gates in factory.qa.zyvrax_gates have to "
            "keep FAILING -- a gate that has never failed has never "
            "been tested. Roll a wave back by rewriting `current` to "
            "the previous link; roll everything back by deleting this "
            "file, and current_master() returns to the frozen "
            "original.",
        "still_open": entry["gates_still_open"],
    }

    common.guard_output(pointer)
    pointer.write_text(json.dumps(record, indent=2) + "\n",
                       encoding="utf-8")

    payload = dict(record)
    payload["stage"] = "c10_promote"
    payload["pointer"] = str(pointer)
    payload["wall_seconds"] = round(time.time() - started, 3)
    common.write_json(out_dir / "c10_promote.json", payload)
    common.announce({
        "stage": "c10_promote", "ok": True,
        "current": record["current"],
        "supersedes": record["supersedes"],
        "chain_length": len(chain),
        "gates_fixed": fixed,
        "gates_still_open": sorted(record["still_open"]),
    })


if __name__ == "__main__":
    main()
