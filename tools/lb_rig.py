"""LB-RIG1 driver -- Lord Beeruz PC humanoid rig and skin weighting.

Outside Blender. Its guard is wider than the retopology driver's: it
re-hashes the approved 0.1.0 master AND every file frozen by
GATE-LB-PC1-VISUAL, before and after each stage. A rig derives from the
frozen retopology; it never writes to it.

    python tools/lb_rig.py <stage> [--out-dir ...] [--set k=v ...]

Stages are the ``gN_*.py`` modules in
``blender_scripts/authoring/lb_rig``.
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

from blender_scripts.authoring.lb_retopo import common as retopo  # noqa: E402

# THE JOIN IS IMPORTED, NOT COPIED. Both drivers had the same defect --
# `stage_outcome` restated the exit code and neither had ever read the
# failure list the stage announces -- so both need the same repair, and
# two copies of a verdict is one verdict and one thing that looks like a
# verdict. `tools/lb_quest.py` borrows `lb_unity`'s guard for the same
# reason. The marker, the census of announced spellings and the join
# rules live in `tools/lb_retopo.py`.
from tools.lb_retopo import (  # noqa: E402
    PASS, join_outcome, read_announcement)

STAGE_DIR = REPO_ROOT / "blender_scripts" / "authoring" / "lb_rig"
FROZEN_DIR = (REPO_ROOT / "builds" / "_work" / "lord-beeruz"
              / "0.2.0-pc-retopo")
DEFAULT_OUT = (REPO_ROOT / "builds" / "_work" / "lord-beeruz"
               / "0.3.0-pc-rig")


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


def guard_frozen() -> dict:
    """Re-prove the 0.1.0 master and every LB-PC1 frozen byte."""
    manifest = json.loads(
        (FROZEN_DIR / "FROZEN.json").read_text(encoding="utf-8"))
    checked = {}
    for relative, entry in sorted(manifest["files"].items()):
        got = sha256_file(FROZEN_DIR / relative)
        if got != entry["sha256"]:
            raise SystemExit(
                f"THE FROZEN LB-PC1 RETOPOLOGY CHANGED: {relative}\n"
                f"  expected {entry['sha256']}\n  got      {got}")
        checked[relative] = got
    master = sha256_file(retopo.MASTER_BLEND)
    if master != retopo.MASTER_SHA256:
        raise SystemExit(f"the approved 0.1.0 master changed: {master}")
    checked["__master_0.1.0__"] = master
    return checked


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


def run_stage(stage: str, out_dir: Path, overrides: dict, timeout: int,
              quiet: bool, run_id=None, stage_dir=None) -> dict:
    # `stage_dir`: a replay runs the recipe from a code snapshot pinned at
    # the recipe's commit (tools/af/lord_z_replay.py); default unchanged
    script = Path(stage_dir or STAGE_DIR) / f"{stage}.py"
    if not script.is_file():
        raise SystemExit(f"no such stage: {script}")

    out_dir.mkdir(parents=True, exist_ok=True)
    job = {"rig_version": "lb-rig1-0.3.0",
           "stage": stage,
           "out_dir": out_dir.as_posix(),
           "frozen_dir": FROZEN_DIR.as_posix(),
           "repo_root": REPO_ROOT.as_posix()}
    job.update(overrides)
    job_path = out_dir / "_jobs" / f"{stage}.job.json"
    job_path.parent.mkdir(parents=True, exist_ok=True)
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")

    before = guard_frozen()
    started = time.time()
    # ADOPTION OF THE SHARED PROTOCOL, not a second implementation.
    # Token creation, PID correlation, the child's half and the timing
    # window belong to `attest.spawn_blender`; this launcher supplies
    # only what is task-specific. The lease is still taken here because
    # the launcher is the only thing alive for the whole
    # open-mutate-save cycle, and the shared spawn's `transaction_env()`
    # still refuses if it is not held.
    run_id = run_id or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    attest_dir = out_dir / "_attest"
    with WriterLease(REPO_ROOT, holder="lb_rig:" + stage):
        proc, parent_record, child_path = attest.spawn_blender(
            blender_exe=blender_exe(), script=script,
            args=["--job", str(job_path)], run_id=run_id,
            lane="lb_rig:" + stage, stage=stage,
            launcher="tools/lb_rig.py", source_path=None,
            out_dir=attest_dir, repo_root=REPO_ROOT, timeout=timeout,
            python_exit_code=17)
        proc.stdout = proc.stdout_text
        proc.stderr = ""
    # DERIVED from both halves. Ownership never reads the return code: a
    # stage can exit 17 on stale input inside a perfectly owned
    # transaction, and calling that unowned would erase the fact that
    # the safety mechanism worked.
    attestation = attest.verify_paths(
        attest_dir / (stage + ".parent-attestation.json"), child_path)
    elapsed = round(time.time() - started, 1)
    after = guard_frozen()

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
        "frozen_unchanged": before == after,
        "frozen_files_checked": len(before),
        "log": log.as_posix(),
        "announced": payload,
        # `ok` keeps its name and its readers, and is now strictly
        # stricter: it was `returncode == 0 and payload is not None`,
        # which is exactly the driver overwriting the producer's
        # verdict. g3_poses announced five clipping failures and this
        # line called it True.
        "ok": verdict["stage_outcome"] == PASS,
        "run_id": run_id,
        # --- OWNERSHIP: was the subprocess safely supervised ---
        "transaction_attestation": attestation["transaction_attestation"],
        "transaction_owner": attestation["transaction_owner"],
        "lease_held_across_subprocess": attestation["lease_held_across_subprocess"],
        "attestation_is_derived": True,
        "attestation": attestation,
        # --- EXECUTION: did the stage work succeed -------------
        # THE RETURN CODE IS KEPT EXACTLY AS IT WAS. `stage_outcome` is
        # no longer a restatement of it; it is the join of this number
        # with what the stage announced. See `lb_retopo.join_outcome`.
        "stage_returncode": proc.returncode,
    }
    result.update(verdict)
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
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    overrides = {}
    for item in args.set:
        key, _, value = item.partition("=")
        overrides[key] = coerce(value)

    result = run_stage(args.stage, Path(args.out_dir), overrides,
                       args.timeout, args.quiet)
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] and result["frozen_unchanged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
