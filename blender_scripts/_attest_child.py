"""Record the child half of a transaction, then run the real stage.

WHY THIS FILE EXISTS INSTEAD OF 46 EDITS. The child half of a
transaction has to be recorded from inside Blender, because that is the
only place `os.getpid()` is the Blender process the launcher spawned --
which is the fact that makes the pid correlation worth anything. Every
stage script could have been taught to do it. That would be 46 copies of
the same six lines, 46 chances to drift, and 46 places a future stage
could forget.

So the launcher runs THIS as `--python`, and it runs the stage. The
stage is executed with `run_name="__main__"`, so its
`if __name__ == "__main__": main()` fires exactly as it does today and
`sys.argv` is rewritten to what it would have received. Nothing in
`blender_scripts/` changes.

IT RECORDS WHAT IT WAS GIVEN AND NOTHING ELSE. There is deliberately no
"I was supervised" field: a stage run by hand outside a transaction gets
here with no token and writes that it had none, which is what makes the
absence detectable rather than invisible. The conclusion belongs to
`attest.verify`, which sees both halves.

RECORDED BEFORE THE STAGE RUNS. A stage that crashes has still proven
which transaction it was launched in, and the parent's non-zero return
code is what marks the run failed. Recording afterwards would lose the
correlation for exactly the runs most worth investigating.
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.supervisor import attest  # noqa: E402


def _split_argv(argv: list) -> tuple:
    """`... -- --af-stage <script> <the stage's own args>`."""
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    if not argv or argv[0] != "--af-stage":
        raise SystemExit(
            "_attest_child.py expects `-- --af-stage <script> [args]`; "
            f"got {argv!r}")
    return argv[1], argv[2:]


def main() -> int:
    script, stage_args = _split_argv(list(sys.argv))
    stage_path = Path(script)
    stage = stage_path.stem

    # THE SOURCE IS THE ONE THE LAUNCHER NAMED, hashed independently
    # here. The first version guessed it from `--job`/`--source` in the
    # stage's own arguments, which meant the child hashed the JOB FILE
    # while the parent hashed the master .blend -- two different files,
    # so they could never agree and the verifier correctly refused every
    # run.
    #
    # WHAT THIS PROVES, EXACTLY: the bytes at that path were the same
    # when the launcher looked and when the child looked, from inside
    # Blender, in a different process. It does NOT prove the stage
    # opened that file -- knowing that would need a bpy-level hook, and
    # claiming it from here would be the kind of overreach this module
    # exists to avoid.
    source = os.environ.get(attest.SOURCE_ENV) or None
    if source and not Path(source).is_file():
        source = None

    record = attest.child_record(stage=stage, source_path=source)
    written = attest.write_child_record(record)
    print(f"[attest] child pid {record['child_pid']} stage {stage} "
          f"transaction {record['inherited_transaction_sha256']} "
          f"-> {written}")

    # HAND THE STAGE BLENDER'S ARGV SHAPE, `--` INCLUDED. Stage scripts
    # parse what follows the separator -- `common.job_from_argv` raises
    # "no job: expected blender ... -- --job <path>" without it -- and
    # the first version of this bootstrap dropped it, so every stage
    # exited 1 before doing any work. The bootstrap must be invisible to
    # the script it wraps, and that includes argv.
    sys.argv = [str(stage_path), "--", *stage_args]
    runpy.run_path(str(stage_path), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
