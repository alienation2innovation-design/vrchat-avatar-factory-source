"""Run the promoted build's OWN stage chain, at the parameters it was
built with, once per value of one switch.

WHY THIS EXISTS. `docs/ARM-HAND-DEFORMATION-BISECT.md` closed the
bisection on `c12_arm_structure`'s wrist rotation, and the wrist repair
that followed measured its candidate at c12 and then ran c13 -> c15 ->
c16 on each stage's DEFAULTS. Those defaults are not what the promoted,
rolled-back generation `9fae9b36c7b0` (`1.7.0-pc-wave3/c15_solved`) was
produced with, so that downstream row INDICATES and does not COMPARE.

A candidate row measured at one parameterisation against a reference row
measured at another is not a comparison; the parameterisation itself
moves the numbers. So this recovers the real chain from the recorded
sidecars and runs it twice, changing exactly one thing.

THE CHAIN, read out of the sidecars rather than guessed
(`builds/_work/lord-beeruz/**/<stem>.json`, field `source`):

    0.9.0-pc-corrected/lord-zyvrax-1.0.0-pc-repaired.blend  b8f1ac698a6b
      -> c12_arm_structure            (all four sub-operations on)
      -> c13_arm_length               hand_scale 1.16 -> c13_hand_116
      -> c15_hand_opposition          contract defaults, theta 50
      -> c16_arm_silhouette           defaults
      -> c15_hand_opposition          theta 32, approach 34,
                                      base_f -0.282, length x1.6
                                                     -> c15_solved

THE C19 THUMB STAGES ARE NOT A SEPARATE LINK. `c19_thumb_solver`
searches; it applies bones only. Its answer is authored by the SECOND
`c15_hand_opposition` pass through the four knobs `theta_deg`,
`approach_deg`, `base_f_fraction` and `thumb_length_scale`, and that is
where `1.7.0-pc-wave3/c15_solved.json` records them, in its own
`applied` block. The eight `c19_thumb_*` blends in that directory are
ablations off `c16_silhouette`, siblings of the promoted build rather
than ancestors of it.

WHAT VARIES. `wrist_carries_roll`, and nothing else. False is the
behaviour the promoted build shipped -- head and tail rotated, `roll`
left behind. True is the repair. `do_wrist` stays True in both: this
switch selects how the correction is REPRESENTED, never whether it
happens.

Every `.blend` is hashed as it is produced, and the hash is written
beside the row that was measured from it.

    python tools/af/chain_likeforlike.py --out <fresh empty dir>

Blender is capacity 1 on this machine; hold the lease for the whole run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
from factory.supervisor.lease import (  # noqa: E402
    WriterLease, transaction_env)
sys.path.insert(0, str(REPO_ROOT))

LB = REPO_ROOT / "blender_scripts" / "authoring" / "lb_correct"
MOTION = REPO_ROOT / "blender_scripts" / "authoring" / "motion"

C12 = LB / "c12_arm_structure.py"
C13 = LB / "c13_arm_length.py"
C15 = LB / "c15_hand_opposition.py"
C16 = LB / "c16_arm_silhouette.py"
AXES = LB / "c23_bend_axis_probe.py"
PROBE = MOTION / "integrity_probe.py"

AVATAR = "lord-zyvrax"


def evidence_root(start: Path) -> Path:
    """Where `builds/` actually is, which in a linked worktree is elsewhere.

    A linked worktree's `.git` is a FILE naming
    `<main>/.git/worktrees/<id>`, so the main checkout is three parents
    up. Read-only, and only to find evidence git deliberately does not
    carry.
    """
    marker = start / ".git"
    if marker.is_file():
        line = marker.read_text(encoding="utf-8").strip()
        if line.startswith("gitdir:"):
            gitdir = Path(line.split(":", 1)[1].strip())
            main = gitdir.parents[2] if len(gitdir.parents) > 2 else None
            if main is not None and (main / "builds").is_dir():
                return main
    return start


WORK = evidence_root(REPO_ROOT) / "builds" / "_work" / "lord-beeruz"
MASTER = WORK / "0.9.0-pc-corrected" / "lord-zyvrax-1.0.0-pc-repaired.blend"
MASTER_SHA = ("b8f1ac698a6b5299d65fd3ce29259d2d4a2f421a"
              "8daad7505148cf2b45bc4042")

#: The promoted build the recovered parameters came from, so a run can
#: say which file it read them out of.
PROMOTED = WORK / "1.7.0-pc-wave3" / "c15_solved.blend"
PROMOTED_SHA = ("9fae9b36c7b008c80b96897f49ee20dee2313832"
                "cd24c6c12f7671484dc2ffce")

#: The chain, exactly as the sidecars record it. `stem` is the output
#: name; `params` are the job fields beyond `out_dir`/`out_stem`/
#: `source_blend`, and an EMPTY dict means the sidecar recorded that
#: stage's defaults, which is a recovered fact and not an assumption.
CHAIN = (
    {"stage": "c12_arm_structure", "script": C12, "stem": "c12_arm_structure",
     "source": "MASTER", "params": {},
     "sidecar": "1.2.0-pc-wave2/c12_arm_structure.json"},
    {"stage": "c13_arm_length", "script": C13, "stem": "c13_hand_116",
     "source": "c12_arm_structure", "params": {"hand_scale": 1.16},
     "sidecar": "1.2.0-pc-wave2/c13_hand_116.json"},
    {"stage": "c15_hand_opposition", "script": C15, "stem": "c15_hand",
     "source": "c13_hand_116", "params": {},
     "sidecar": "1.2.0-pc-wave2/c15_hand.json"},
    {"stage": "c16_arm_silhouette", "script": C16, "stem": "c16_silhouette",
     "source": "c15_hand", "params": {},
     "sidecar": "1.2.0-pc-wave2/c16_silhouette.json"},
    {"stage": "c15_hand_opposition", "script": C15, "stem": "c15_solved",
     "source": "c16_silhouette",
     "params": {"theta_deg": 32.0, "approach_deg": 34.0,
                "base_f_fraction": -0.282, "thumb_length_scale": 1.6},
     "sidecar": "1.7.0-pc-wave3/c15_solved.json"},
)

LANES = (("control", False), ("candidate", True))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def blender_exe() -> Path:
    from factory.blender_locator import locate_blender
    return locate_blender().exe


def run_blender(script: Path, argv: list[str], log: Path) -> int:
    """Run one Blender script and return ITS exit code.

    Nothing is piped. stdout and stderr go to a file, which is read
    afterwards, so no downstream command can supply the status. Same
    argument as `tools/af/runner.py`, which this deliberately mirrors
    rather than shelling out to per stage.
    """
    log.parent.mkdir(parents=True, exist_ok=True)
    # THE LAUNCHER OWNS THE TRANSACTION -- held across the whole
    # subprocess, because Blender loads before the script's first line
    # and flushes after its last.
    with log.open("wb") as handle,             WriterLease(REPO_ROOT, holder=f"chain_likeforlike:{script.stem}"):
        proc = subprocess.run(
            [str(blender_exe()), "--background", "--factory-startup",
             "--python-exit-code", "17", "--python", str(script), "--",
             *argv],
            stdout=handle, stderr=subprocess.STDOUT, timeout=3600,
            env=transaction_env())
    return proc.returncode


def write_job(out_dir: Path, stem: str, payload: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stem}.job.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def build_lane(name: str, carries_roll: bool, out_root: Path) -> dict:
    lane_dir = out_root / name
    lane_dir.mkdir(parents=True, exist_ok=True)
    produced: dict[str, Path] = {}
    rows = []

    for link in CHAIN:
        stem = link["stem"]
        source = (MASTER if link["source"] == "MASTER"
                  else produced[link["source"]])
        params = dict(link["params"])
        if link["stage"] == "c12_arm_structure":
            params["wrist_carries_roll"] = carries_roll
        job = write_job(lane_dir, stem, {
            "stage": link["stage"],
            "out_dir": lane_dir.as_posix(),
            "out_stem": stem,
            "source_blend": source.as_posix(),
            **params,
        })
        log = lane_dir / "_logs" / f"{stem}.log"
        started = time.time()
        code = run_blender(link["script"], ["--job", str(job)], log)
        blend = lane_dir / f"{stem}.blend"
        row = {
            "stage": link["stage"], "stem": stem,
            "source": source.as_posix(), "params": params,
            "exit_code": code, "seconds": round(time.time() - started, 1),
            "log": log.as_posix(),
            "recovered_from": link["sidecar"],
        }
        if code != 0:
            row["blend_sha256"] = None
            row["outcome"] = "FAILED"
            rows.append(row)
            return {"lane": name, "wrist_carries_roll": carries_roll,
                    "stages": rows, "outcome": "FAILED"}
        row["blend_sha256"] = sha256(blend)
        row["outcome"] = "OK"
        if link["stage"] == "c12_arm_structure":
            # The two wrist facts live in c12's own sidecar and nowhere
            # downstream: `wrist_rest_deviation_deg` is the red gate the
            # rotation exists to clear, and `wrist_frame_carry_error_deg`
            # is how far each carried bone's rest FRAME landed from where
            # a rigid rotation would have put it.
            side = json.loads(
                (lane_dir / f"{stem}.json").read_text("utf-8"))
            row["wrist"] = {
                "carries_roll": side.get("wrist_carries_roll"),
                "applied": side.get("applied"),
                "before_deviation_deg":
                    side.get("before", {}).get("wrist_rest_deviation_deg"),
                "after_deviation_deg":
                    side.get("after", {}).get("wrist_rest_deviation_deg"),
                "frame_carry_error_deg":
                    side.get("wrist_frame_carry_error_deg"),
                "moves": {s: (side.get("moves", {}).get(s, {})
                              .get("wrist_rotated_deg"))
                          for s in ("Left", "Right")},
            }
        rows.append(row)
        produced[stem] = blend
        print(f"  [{name}] {stem}: exit {code} "
              f"{row['blend_sha256'][:12]} ({row['seconds']}s)")

    return {"lane": name, "wrist_carries_roll": carries_roll,
            "stages": rows, "outcome": "OK",
            "final_blend": produced["c15_solved"].as_posix(),
            "final_sha256": sha256(produced["c15_solved"])}


def measure(blend: Path, lane_dir: Path, tag: str) -> dict:
    """Integrity probe + bend-axis probe on one finished blend."""
    out = {}
    probe_dir = lane_dir / f"_probe_{tag}"
    code = run_blender(
        PROBE, ["--blend", str(blend), "--avatar", AVATAR,
                "--out", str(probe_dir)],
        lane_dir / "_logs" / f"probe_{tag}.log")
    out["integrity_exit_code"] = code
    if code == 0:
        out["integrity"] = json.loads(
            (probe_dir / "integrity_probe.json").read_text("utf-8"))

    axes_dir = lane_dir / f"_axes_{tag}"
    job = write_job(axes_dir, f"axes_{tag}", {
        "stage": "c23_bend_axis_probe",
        "out_dir": axes_dir.as_posix(),
        "out_stem": f"axes_{tag}",
        "source_blend": blend.as_posix(),
        "avatar_id": AVATAR,
    })
    code = run_blender(AXES, ["--job", str(job)],
                       lane_dir / "_logs" / f"axes_{tag}.log")
    out["axes_exit_code"] = code
    if code == 0:
        report = json.loads(
            (axes_dir / f"axes_{tag}.json").read_text("utf-8"))
        out["axes"] = {
            side: {digit: [(row or {}).get("axis"), (row or {}).get("sign")]
                   for digit, row in digits.items()}
            for side, digits in report["sides"].items()}
    return out


def row_of(integrity: dict) -> dict:
    """The bisection's row, from the probe's own facts. No thresholds."""
    opp = integrity["hands"]["hand.opposition"]
    gest = integrity["hands"]["hand.gestures"]
    from factory.motion.gates import GATE_LIBRARY
    gate = GATE_LIBRARY["no_digit_interpenetration"]
    verdicts = {sweep: gate.evaluate({"hands": integrity["hands"][sweep]})
                for sweep in ("hand.opposition", "hand.gestures")}
    return {
        "dx": opp.get("distal_cross_digit_self_intersections"),
        "worst_mm": opp.get("worst_distal_cross_digit_overlap_mm"),
        "gest": gest.get("distal_cross_digit_self_intersections"),
        "cd": opp.get("cross_digit_self_intersections"),
        "si": opp.get("self_intersections"),
        "worst_si_mm": opp.get("worst_self_intersection_overlap_mm"),
        "crease_deg": opp.get("worst_crease_growth_deg"),
        "area_ratio": opp.get("worst_face_area_ratio"),
        "thumb_pinch_gap_mm": opp.get("thumb_pinch_gap_mm"),
        "fist_worst_cross_digit_aspect": gest.get(
            "fist_worst_cross_digit_aspect"),
        "digits_measured": opp.get("digits_measured"),
        "undeclared_digits_measured": opp.get("undeclared_digits_measured"),
        "declared_digits_not_measured": opp.get(
            "declared_digits_not_measured"),
        "gate": {sweep: {"status": v["status"], "measured": v.get("measured")}
                 for sweep, v in verdicts.items()},
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="chain_likeforlike")
    parser.add_argument("--out", required=True,
                        help="a FRESH, EMPTY directory")
    parser.add_argument("--lane", action="append", default=None,
                        choices=[n for n, _ in LANES])
    args = parser.parse_args(argv)

    out_root = Path(args.out).resolve()
    if out_root.exists() and any(out_root.iterdir()):
        raise SystemExit(
            f"REFUSED: {out_root} is not empty. A previous run's "
            f"hand_*.json has already been lost this way once; every "
            f"chain writes into a fresh directory.")
    out_root.mkdir(parents=True, exist_ok=True)

    measured = sha256(MASTER)
    if measured != MASTER_SHA:
        raise SystemExit(
            f"REFUSED: the master hashes {measured}, not {MASTER_SHA}. "
            f"Refusing to report a verdict for a file somebody swapped.")

    wanted = args.lane or [n for n, _ in LANES]
    result = {
        "tool": "chain_likeforlike",
        "master": {"path": MASTER.as_posix(), "sha256": measured},
        "promoted_reference": {
            "path": PROMOTED.as_posix(), "sha256": PROMOTED_SHA,
            "on_disk_sha256": (sha256(PROMOTED) if PROMOTED.is_file()
                               else None)},
        "chain": [{k: (v.as_posix() if isinstance(v, Path) else v)
                   for k, v in link.items()} for link in CHAIN],
        "lanes": {},
    }

    for name, carries in LANES:
        if name not in wanted:
            continue
        print(f"== lane {name} (wrist_carries_roll={carries}) ==")
        lane = build_lane(name, carries, out_root)
        if lane["outcome"] == "OK":
            lane_dir = out_root / name
            final = Path(lane["final_blend"])
            lane["measurement"] = measure(final, lane_dir, "final")
            if "integrity" in lane["measurement"]:
                lane["row"] = row_of(lane["measurement"]["integrity"])
            print(f"  [{name}] row: "
                  f"{json.dumps(lane.get('row', {}), sort_keys=True)}")
        result["lanes"][name] = lane

    (out_root / "chain_likeforlike.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print(f"\nwrote {out_root / 'chain_likeforlike.json'}")
    bad = [n for n, l in result["lanes"].items() if l["outcome"] != "OK"]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
