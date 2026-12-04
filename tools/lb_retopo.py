"""LB-PC1 driver -- runs the Lord Beeruz PC retopology stages.

Outside Blender. Its one non-obvious job is the GUARD: the approved
0.1.0 master is re-hashed before and after every single stage, and a
stage whose run changed those bytes is a hard failure, not a warning.

    python tools/lb_retopo.py <stage> [--out-dir ...] [--set k=v ...]

Stages are the ``sNN_*.py`` modules in
``blender_scripts/authoring/lb_retopo``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# THE LAUNCHER OWNS THE TRANSACTION. Blender loads the .blend before the
# --python script's first line and flushes after its last, so a lease
# taken inside the script would protect the middle of the mutation and
# leave both ends open. This process is the only thing alive for the
# whole open-mutate-save cycle, so it holds the capacity-1 lease across
# the subprocess and passes an inherited-transaction token down.
from factory.supervisor import attest  # noqa: E402
from factory.supervisor.lease import WriterLease, transaction_env  # noqa: E402

sys.path.insert(0, str(REPO_ROOT))

from blender_scripts.authoring.lb_retopo import common  # noqa: E402

STAGE_DIR = REPO_ROOT / "blender_scripts" / "authoring" / "lb_retopo"
DEFAULT_OUT = REPO_ROOT / "builds" / "_work" / "lord-beeruz" / "0.2.0-pc-retopo"


def blender_exe() -> str:
    cfg = tomllib.loads(
        (REPO_ROOT / "config" / "factory.toml").read_text(encoding="utf-8"))
    exe = cfg["blender"]["exe"]
    if not Path(exe).is_file():
        raise SystemExit(f"pinned Blender missing: {exe}")
    return exe


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def guard_master() -> str:
    got = sha256_file(common.MASTER_BLEND)
    if got != common.MASTER_SHA256:
        raise SystemExit(
            "THE APPROVED MASTER CHANGED.\n"
            f"  expected {common.MASTER_SHA256}\n  got      {got}\n"
            f"  {common.MASTER_BLEND}")
    return got


def coerce(text: str):
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    lowered = text.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    return text


# ---------------------------------------------------------------------
# THE JOIN -- an exit code is not a verdict
# ---------------------------------------------------------------------
# A return code says THE PROCESS DID NOT CRASH. It has never said the
# measurements passed, and this repository already knows Blender exits 0
# on an uncaught exception. Both drivers used to write
#
#     "stage_outcome": "PASS" if proc.returncode == 0 else "FAIL"
#
# and neither had ever read the failure list the stage announces beside
# it. The g3_poses run of 20260905 announced FIVE clipping failures --
# shoulder raise, elbow bend, hip flex, knee bend, neck turn -- exited
# 0, and was recorded by its driver as `stage_outcome: PASS`, `ok:
# true`. Lane w1-instrument-guards then made the STAGE derive its own
# `ok` from its failures; that did not close it, because the driver
# overwrote the producer's verdict with its own.
#
# So `stage_outcome` is now the JOIN of both facts. `stage_returncode`
# stays exactly what it always was, the announcement is recorded beside
# it, and `stage_outcome_joined` names what went into the verdict. A
# reader must be able to see that a stage exited 0 and still failed.

PASS, FAIL, UNMEASURED = "PASS", "FAIL", "UNMEASURED"

MARKER, MARKER_END = "<<<LBRETOPO>>>", "<<<END>>>"

#: THE CENSUS OF ANNOUNCED SPELLINGS. `failures` is the one g3_poses
#: uses; assuming it was the only one is how a key nobody looked for
#: becomes a failure nobody saw. Taken 2026-09-08 from every
#: `common.announce(...)` call site under
#: `blender_scripts/authoring/lb_retopo/` (12 stages) and
#: `blender_scripts/authoring/lb_rig/` (7 stages), and cross-checked
#: against the 19 announcements recorded in the shipped
#: `0.2.0-pc-retopo` and `0.3.0-pc-rig` logs.
#:
#: Each entry is (kind, joined, producers). Everything here is RECORDED;
#: only `joined=True` entries decide `stage_outcome`. The line between
#: them is deliberate and is the one rule this driver will not cross:
#: **a driver joins only what is a failure by its own name.** A verdict
#: on a measurement needs a threshold, and a driver that invents a
#: threshold is authoring a gate it does not own.
ANNOUNCED_SIGNALS = {
    # -- the producer's own verdict ----------------------------------
    "ok": ("verdict", True,
           "every stage; g3_poses and s3_limbs derive it, the other 17 "
           "announce it as a literal True"),

    # -- lists that are failures by their own name -------------------
    "failures": ("failure_list", True, "lb_rig/g3_poses.py:101"),
    "failing_joints": ("failure_list", True, "lb_retopo/s3_limbs.py:541"),
    "name_mismatches": ("failure_list", True, "lb_retopo/s10_review.py:289"),
    "missing": ("failure_list", True,
                "lb_rig/g0_measure.py:300, from report['joints_missing']"),
    "failure_count": ("failure_count", True, "lb_rig/g3_poses.py:102"),

    # -- assertions that are failures when they are not True ---------
    "normalised": ("assertion", True,
                   "lb_rig/g2_weights.py:350 and lb_rig/g4_qa.py:265"),
    "humanoid_valid": ("assertion", True, "lb_rig/g4_qa.py:263"),
    "feet_at_z0": ("assertion", True, "lb_retopo/s5_finalize.py:224"),
    "rest_is_identity": ("assertion", True, "lb_rig/g5_finalize.py:128"),
    "comparison_matched": ("assertion", True, "lb_retopo/s9_board.py:237"),

    # -- MEASUREMENTS: recorded, never joined ------------------------
    # `pairs` is the count of overlapping UV face pairs. The shipped,
    # approved retopology announces 77 (s7_uvprobe) and 66
    # (s11_uvexperiment) at 0.0435% and 0.0484% of covered area. The
    # stage's own verdict is a percentage against a threshold this
    # driver does not own; joining the raw count would fabricate a FAIL
    # on the approved run.
    "pairs": ("measurement", False, "lb_retopo/s7_uvprobe.py:123, s11:169"),
    "overlap_pct": ("measurement", False, "lb_retopo/s7_uvprobe.py:122"),
    # `zero_influence` IS a real defect count and it is already gated,
    # with an argued absolute limit of 0, by
    # `factory/motion/rigweights.py` -- which reads this same fact under
    # three producer spellings. The driver records it and does not
    # re-adjudicate a gate that exists.
    "zero_influence": ("measurement", False, "lb_rig/g2_weights.py:352"),
    "max_influences": ("measurement", False, "lb_rig/g2_weights.py:349"),
    "symmetry_worst_mm": ("measurement", False, "lb_rig/g4_qa.py:264"),
    "shell_boundary_edges": ("measurement", False, "lb_retopo/s2_face.py:498"),
    "src_to_retopo_p95_mm": ("measurement", False, "lb_retopo/s8_qa.py:210"),
    "retopo_to_src_p95_mm": ("measurement", False, "lb_retopo/s8_qa.py:211"),
    "silhouette_iou_front": ("measurement", False, "lb_retopo/s8_qa.py:212"),
    "triangles": ("measurement", False, "s1_scaffold, s5_finalize, s8_qa"),
    "triangles_total": ("measurement", False, "s2_face, s3_limbs"),
    "bones": ("measurement", False, "lb_rig/g1_armature.py:226, g5:127"),
    "joints": ("measurement", False, "lb_rig/g0_measure.py:299"),
    "poses": ("measurement", False, "lb_rig/g3_poses.py:100"),
}

#: Keys that carry no claim about success at all -- paths, labels and
#: the stage's own name. Listed so that everything ELSE the driver does
#: not recognise can be reported as unrecognised rather than ignored.
ANNOUNCED_INERT_KEYS = frozenset({
    "stage", "sheet", "sheets", "blend", "proxy_blend", "label",
    "contact_sheet", "wireframe_sheet", "treatments", "digits",
    "coverage", "eye_cap_filled_pct", "best_utilisation",
    "ok_is_derived_from", "ok_means", "ok_claim_scope", "ok_scope",
})


def _signal_state(kind: str, value) -> str:
    """PASS / FAIL / UNMEASURED for one announced signal."""
    if kind == "verdict":
        return PASS if value is True else (
            UNMEASURED if value is None else FAIL)
    if kind == "failure_list":
        if value is None:
            return UNMEASURED
        return PASS if not value else FAIL
    if kind == "failure_count":
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return UNMEASURED
        return PASS if value == 0 else FAIL
    if kind == "assertion":
        # Strict. An assertion announced as null is the stage saying it
        # did not establish the thing, and UNMEASURED is never PASS.
        return PASS if value is True else (
            FAIL if value is False else UNMEASURED)
    return PASS  # a measurement is never joined; see ANNOUNCED_SIGNALS


def read_announcement(stdout: str) -> tuple:
    """The stage's announcement, or the reason there isn't one.

    Returns ``(payload, error)``. A malformed announcement used to raise
    out of `json.loads` and take the driver down with a traceback AFTER
    Blender had already run; it is now an UNMEASURED verdict with the
    reason recorded, which is a fact rather than a crash.
    """
    if MARKER not in stdout:
        return None, f"the stage printed no {MARKER} announcement"
    chunk = stdout.split(MARKER, 1)[1]
    if MARKER_END not in chunk:
        return None, (f"the announcement opened with {MARKER} and never "
                      f"closed with {MARKER_END}")
    try:
        payload = json.loads(chunk.split(MARKER_END, 1)[0])
    except ValueError as exc:
        return None, f"the announcement is not valid JSON: {exc}"
    if not isinstance(payload, dict):
        return None, (f"the announcement is a {type(payload).__name__}, "
                      f"not an object, so it carries no verdict")
    return payload, None


def join_outcome(returncode: int, payload, announcement_error=None) -> dict:
    """`stage_outcome` from the return code AND the announcement.

    THE RULES, in order:

      1. a non-zero return code is FAIL, whatever was announced;
      2. no payload, or one that did not parse, is UNMEASURED -- and
         UNMEASURED is NEVER PASS;
      3. a payload that announced nothing joinable about its own success
         is UNMEASURED for the same reason;
      4. any joined signal that FAILs makes the stage FAIL, and the
         record NAMES which ones decided it;
      5. FAIL outranks UNMEASURED, the same way `attest._verdict` makes
         a contradiction outrank an absence: reporting only the gap
         would understate a thing that is actively wrong;
      6. otherwise PASS.

    The two facts stay separate in the record. `stage_returncode` is
    untouched; `announced_*` is what the stage said; `stage_outcome` is
    the join and `stage_outcome_joined` says what it joined.
    """
    signals, unrecognised = {}, []
    if isinstance(payload, dict):
        for key, value in payload.items():
            entry = ANNOUNCED_SIGNALS.get(key)
            if entry is None:
                if key not in ANNOUNCED_INERT_KEYS:
                    unrecognised.append(key)
                continue
            kind, joined, producers = entry
            signals[key] = {"value": value, "kind": kind, "joined": joined,
                            "state": _signal_state(kind, value),
                            "producers": producers}

    joined_signals = {k: s for k, s in signals.items() if s["joined"]}
    failing = {k: s for k, s in joined_signals.items() if s["state"] == FAIL}
    unmeasured = {k: s for k, s in joined_signals.items()
                  if s["state"] == UNMEASURED}

    joined_facts = ["stage_returncode"]
    decided_by, outcome = [], PASS

    if returncode != 0:
        outcome = FAIL
        decided_by.append(f"stage_returncode {returncode} is non-zero")
    if payload is None:
        outcome = FAIL if outcome == FAIL else UNMEASURED
        decided_by.append(announcement_error
                          or "the stage announced no payload")
    else:
        joined_facts.append("announcement")
        if not joined_signals:
            outcome = FAIL if outcome == FAIL else UNMEASURED
            decided_by.append(
                "the stage announced a payload that says nothing about "
                "its own success: none of "
                + ", ".join(sorted(k for k, v in ANNOUNCED_SIGNALS.items()
                                   if v[1])) + " is present")
        for key, sig in sorted(failing.items()):
            outcome = FAIL
            joined_facts.append("announced." + key)
            decided_by.append(_named_failure(key, sig))
        for key, sig in sorted(unmeasured.items()):
            if outcome != FAIL:
                outcome = UNMEASURED
            joined_facts.append("announced." + key)
            decided_by.append(
                f"announced.{key} is {json.dumps(sig['value'])}, which "
                f"establishes nothing, and UNMEASURED is never PASS")
        if outcome == PASS:
            joined_facts.extend("announced." + k
                                for k in sorted(joined_signals))

    return {
        "stage_outcome": outcome,
        "stage_outcome_joined": joined_facts,
        "stage_outcome_decided_by": decided_by,
        "announced_ok": (payload or {}).get("ok")
        if isinstance(payload, dict) else None,
        "announced_failures": {k: s["value"] for k, s in failing.items()},
        "announced_signals": signals,
        "announced_unrecognised_keys": sorted(unrecognised),
        "announcement_error": announcement_error,
        "stage_outcome_why":
            "the return code says the process did not crash; it has never "
            "said the measurements passed. This field joins it with what "
            "the stage announced. `stage_returncode` beside it is the raw "
            "exit code and is unchanged. It also SUPERSEDES "
            "`attestation.stage_outcome`, which is derived from the return "
            "code alone because `attest.verify_paths` correlates the two "
            "attestation halves and never sees the announcement.",
    }


def _named_failure(key: str, sig: dict) -> str:
    """Name WHICH failures decided the verdict, not merely that some did."""
    value = sig["value"]
    if sig["kind"] == "failure_list":
        # DEFENSIVE ON PURPOSE. `_signal_state` calls any truthy value
        # under a failure-list spelling a FAIL, which is right -- but a
        # stage announcing `failures: 5` instead of a list would take
        # `len()` and `list()` with it, and a driver that crashes while
        # naming a failure has lost the failure.
        if not isinstance(value, (list, tuple)):
            return (f"announced.{key} is {json.dumps(value)}, which is not "
                    f"a list of failures but is not empty either")
        named = ", ".join(
            str(item.get("pose") or item.get("joint") or item.get("name")
                or item) if isinstance(item, dict) else str(item)
            for item in value[:12])
        return (f"announced.{key} holds {len(value)} entr"
                f"{'y' if len(value) == 1 else 'ies'}: {named}")
    if sig["kind"] == "failure_count":
        return f"announced.{key} is {value}, not 0"
    if sig["kind"] == "verdict":
        return f"the stage announced ok={json.dumps(value)}"
    return f"announced.{key} is {json.dumps(value)}, not True"


def run_stage(stage: str, out_dir: Path, overrides: dict, timeout: int,
              quiet: bool, run_id: str | None = None, stage_dir=None) -> dict:
    # `stage_dir`: a replay runs the recipe from a code snapshot pinned at
    # the recipe's commit (tools/af/lord_z_replay.py); default unchanged
    script = Path(stage_dir or STAGE_DIR) / f"{stage}.py"
    if not script.is_file():
        raise SystemExit(f"no such stage: {script}")
    # Carried on BOTH attestation halves. `attest.verify` refuses a
    # parent and child whose run ids differ, which is what stops
    # evidence from two runs being combined into one proof.
    run_id = run_id or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())

    out_dir.mkdir(parents=True, exist_ok=True)
    job = {"retopo_version": "lb-pc1-retopo-0.2.0",
           "stage": stage,
           "out_dir": out_dir.as_posix(),
           "repo_root": REPO_ROOT.as_posix()}
    job.update(overrides)
    job_path = out_dir / "_jobs" / f"{stage}.job.json"
    job_path.parent.mkdir(parents=True, exist_ok=True)
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")

    before = guard_master()
    started = time.time()
    # ROUTED THROUGH THE SHARED SPAWN, not a subprocess.run of its own.
    # `attest.spawn_blender` still calls `transaction_env()` -- which
    # still refuses unless this process holds the lease -- and adds the
    # half of the evidence that was missing everywhere: the CHILD's.
    # Before this, every launcher stamped a token onto a child that
    # never read it, so `transaction_owner` could only ever be reported
    # as null. See factory/supervisor/attest.py.
    with WriterLease(REPO_ROOT, holder="lb_retopo:" + stage):
        proc, parent_attestation, child_path = attest.spawn_blender(
            blender_exe=blender_exe(), script=script,
            args=["--job", str(job_path)],
            run_id=run_id,
            lane="lb_retopo:" + stage, stage=stage,
            launcher="tools/lb_retopo.py",
            source_path=common.MASTER_BLEND,
            out_dir=out_dir / "_attest", repo_root=REPO_ROOT,
            timeout=timeout, python_exit_code=17)
        proc.stdout = proc.stdout_text
        proc.stderr = ""
    elapsed = round(time.time() - started, 1)
    after = guard_master()

    # DERIVED, never asserted by either side. The launcher does not get
    # to conclude it owned the transaction, and the stage does not get
    # to claim it was supervised; `verify` correlates the two halves and
    # refuses if they disagree about token, pid, run id or source.
    attestation = attest.verify_paths(
        out_dir / "_attest" / f"{stage}.parent-attestation.json",
        child_path)

    log = out_dir / "_logs" / f"{stage}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(
        f"$ blender --background --python {script}\n"
        f"rc={proc.returncode} seconds={elapsed}\n"
        f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}\n",
        encoding="utf-8")

    payload, announcement_error = read_announcement(proc.stdout)
    verdict = join_outcome(proc.returncode, payload, announcement_error)

    result = {
        "stage": stage,
        "returncode": proc.returncode,
        "seconds": elapsed,
        "master_sha256_before": before,
        "master_sha256_after": after,
        "master_unchanged": before == after == common.MASTER_SHA256,
        "log": log.as_posix(),
        "announced": payload,
        # DERIVED BY THE VERIFIER, not written by this process. These
        # two fields read `null` on run 20260905T223801Z because no
        # child half existed to correlate; they are now answered or
        # they are refused, never assumed.
        "run_id": run_id,
        # --- OWNERSHIP: was the subprocess safely supervised ---------
        # Migrated before the ownership/execution split existed; brought
        # to the canonical shape so every Family A launcher reports the
        # two dimensions the same way.
        "transaction_attestation": attestation["transaction_attestation"],
        "transaction_owner": attestation["transaction_owner"],
        "lease_held_across_subprocess":
            attestation["lease_held_across_subprocess"],
        "attestation_is_derived": True,
        "attestation": attestation,
        # --- EXECUTION: did the stage work succeed -------------------
        # THE RETURN CODE IS KEPT EXACTLY AS IT WAS. `stage_outcome` is
        # no longer a restatement of it; it is the join of this number
        # with what the stage announced. See `join_outcome`.
        "stage_returncode": proc.returncode,
    }
    result.update(verdict)
    # `ok` keeps its name and its readers, and is now strictly stricter:
    # everything that was False before is still False, and a stage that
    # exited 0 with announced failures is no longer True.
    result["ok"] = verdict["stage_outcome"] == PASS
    if not result["ok"] and not quiet:
        sys.stderr.write(proc.stdout[-6000:] + "\n")
        sys.stderr.write(proc.stderr[-6000:] + "\n")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--set", action="append", default=[],
                        metavar="KEY=VALUE")
    parser.add_argument("--run-id", default=None,
                        help="ties the parent and child attestation "
                             "halves to one run; generated if absent")
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    overrides = {}
    for item in args.set:
        key, _, value = item.partition("=")
        overrides[key] = coerce(value)

    result = run_stage(args.stage, Path(args.out_dir), overrides,
                       args.timeout, args.quiet, args.run_id)
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] and result["master_unchanged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
