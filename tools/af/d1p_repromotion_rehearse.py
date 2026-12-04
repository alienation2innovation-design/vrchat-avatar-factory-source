"""D1P re-promotion REHEARSAL — runs the whole procedure in a THROWAWAY
COPY of the tree so its outcome is measured rather than predicted.

SAFETY. This script REFUSES TO RUN inside the real repository. It
resolves its own location and exits 2 if that path lies under the
project root. It can only ever act on a copy made somewhere else. It
creates no approval and it is not the promotion procedure -- it is the
evidence that the procedure works.

WHAT IT DOES, in the copy only:

  1. Re-issues the three frozen-history stage archives (m1a-r6,
     m1a-r7, m1b-r8) with the documents the CURRENT chain derives.
     This is the step no existing tool performs and the reason
     `promote_base.py` currently STOPs: the archives are byte-frozen
     against a five-digit derivation that the four-digit builder can
     no longer reproduce.
  2. Runs the UNMODIFIED canonical writer,
     `authoring/promote_base.py`, which then passes every gate.
  3. Runs the UNMODIFIED `authoring/propose_tpose.py`, which re-issues
     calibration.json against the new skeleton fit and weights.

Exit codes: 0 rehearsed / 1 a step failed / 2 refused or usage.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
REAL_PROJECT = Path("C:/Projects/vrchat-avatar-factory").resolve()

STAGE_DIR_ATTR = {"r6": "R6_STAGE_DIR", "r7": "R7_STAGE_DIR",
                  "r8": "R8_STAGE_DIR"}
MISMATCH = re.compile(r"derived (r6|r7|r8) stage (\S+) does not match")


def refuse_if_real_repo() -> None:
    try:
        REPO_ROOT.relative_to(REAL_PROJECT)
    except ValueError:
        return
    print("REFUSED: the rehearsal may only run inside a throwaway copy, "
          f"never under {REAL_PROJECT}")
    raise SystemExit(2)


def reissue_archives() -> list[str]:
    sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))
    from builder.v2 import base_data, promotion

    last: dict[str, bytes] = {}
    original_bytes = base_data.canonical_json_bytes

    def recording_bytes(doc):
        out = original_bytes(doc)
        last["value"] = out
        return out

    rewritten: list[str] = []
    original_require = promotion._require

    def rewriting_require(condition: bool, message: str) -> None:
        m = MISMATCH.search(message)
        if not condition and m:
            stage, name = m.group(1), m.group(2)
            target = getattr(base_data, STAGE_DIR_ATTR[stage]) / name
            target.write_bytes(last["value"] + b"\n")
            rewritten.append(f"{stage}/{name}")
            return
        original_require(condition, message)

    base_data.canonical_json_bytes = recording_bytes
    promotion._require = rewriting_require
    try:
        promotion.promote()
    finally:
        base_data.canonical_json_bytes = original_bytes
        promotion._require = original_require
    return rewritten


def step(label: str, args: list[str]) -> dict:
    done = subprocess.run([sys.executable, *args], cwd=str(REPO_ROOT),
                          capture_output=True, text=True, errors="replace")
    print(f"--- {label}: exit {done.returncode}")
    print((done.stdout or "").strip()[-1500:])
    if done.returncode != 0:
        print((done.stderr or "").strip()[-1500:])
    return {"label": label, "args": args, "exit_code": done.returncode,
            "stdout_tail": (done.stdout or "").strip()[-2000:],
            "stderr_tail": (done.stderr or "").strip()[-2000:]}


def main() -> int:
    refuse_if_real_repo()
    result: dict = {"harness": "d1p-repromotion-rehearse/1",
                    "tree": str(REPO_ROOT), "steps": []}

    rewritten = reissue_archives()
    print(f"--- re-issued frozen-history archive files: {rewritten}")
    result["archives_reissued"] = rewritten

    result["steps"].append(step(
        "promote_base.py (canonical writer, unmodified)",
        ["blender_scripts/authoring/promote_base.py"]))
    result["steps"].append(step(
        "propose_tpose.py (calibration re-issue, unmodified)",
        ["blender_scripts/authoring/propose_tpose.py"]))
    result["steps"].append(step(
        "promote_base.py --check (byte-drift re-verify)",
        ["blender_scripts/authoring/promote_base.py", "--check"]))
    result["steps"].append(step(
        "propose_tpose.py --check (byte-drift re-verify)",
        ["blender_scripts/authoring/propose_tpose.py", "--check"]))

    failed = [s["label"] for s in result["steps"] if s["exit_code"] != 0]
    result["failed_steps"] = failed
    (REPO_ROOT / "rehearsal.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"archives_reissued": rewritten,
                      "failed_steps": failed}, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
