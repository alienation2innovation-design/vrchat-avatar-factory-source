"""The entire body of the future managed Stop hook. A switch, not a scheduler.

NOT INSTALLED. `docs/MANAGED-STOP-HOOK-DRAFT.md` explains why: the
managed settings set `allowManagedHooksOnly: true` and require
administrator elevation, so a project hook would not run and writing one
would look like enforcement without being any.

WHAT THIS MAY CONTAIN, AND WHAT IT MAY NOT. It invokes `af-lead`, reads
the exit code, and answers. That is all. Any threshold, capacity number,
reason vocabulary or notion of READY living here would be a SECOND
orchestration policy, and two policies drift -- which is the whole
failure this repository has been correcting. The repository is the
source of truth; this file is the switch that obeys it.
`tests/unit/af/test_stop_hook_draft.py` asserts that mechanically rather
than trusting a reviewer to notice.

FAIL CLOSED, ALWAYS. If `af-lead` cannot be reached, cannot be parsed,
or times out, this REFUSES the stop. A check that cannot run must not
report success -- the same rule that makes an unmeasured exit code a
non-zero one in `tools/af/runner.py`. The cost is a Lead that cannot end
a turn while the gate is broken, and that is loud on purpose.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

#: `af-lead`'s contract, restated nowhere else. 0 is the only code that
#: means "a terminal verdict was genuinely earned".
ALLOW_STOP = 0
LEAD_TIMEOUT = 300


def ask_the_repository(repo_root=REPO_ROOT, timeout=LEAD_TIMEOUT,
                       record=True) -> dict:
    """Run af-lead and report what it said. No interpretation.

    `record` IS NOT A CONVENIENCE. When the hook is doing its actual job
    -- deciding a real stop -- the assessment must be durable, so it
    passes `--record` and a chronicle row is written. A SELF-TEST must
    not, and this parameter exists because it did.

    `test_the_self_test_installs_nothing` called `_self_test(REPO_ROOT)`,
    which ran `af-lead --json --record` against the live repository, and
    a unit test appended a real `orchestration_assessment` to
    `chronicle/lord-zyvrax/events.jsonl` -- seq 378, timestamped inside
    the gate that was running at the time. A test that writes production
    history is a test that changes the thing it is measuring, and this
    log is the factory's evidence of record.
    """
    command = [sys.executable, "-m", "tools.af.lead", "--json"]
    if record:
        command.append("--record")
    try:
        done = subprocess.run(command, cwd=str(repo_root),
                              capture_output=True, text=True,
                              timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"reachable": False, "exit_code": None, "recorded": False,
                "why": "af-lead could not be run: "
                       + type(exc).__name__ + ": " + str(exc)}

    verdict = None
    try:
        verdict = json.loads(done.stdout).get("verdict")
    except ValueError:
        pass                      # a missing verdict is handled below
    return {"reachable": True, "exit_code": done.returncode,
            "verdict": verdict, "recorded": bool(record),
            "stdout": done.stdout[-4000:],
            "stderr": done.stderr[-2000:]}


def decide(answer: dict) -> dict:
    """Allow the stop only on an unambiguous terminal answer."""
    if not answer.get("reachable"):
        return {"allow": False, "why": answer.get("why", "af-lead "
                "unreachable"), "failed_closed": True}
    code = answer.get("exit_code")
    if code is None:
        return {"allow": False, "failed_closed": True,
                "why": "af-lead produced no exit code"}
    if code == ALLOW_STOP:
        if not answer.get("verdict"):
            # Exit 0 with no parseable verdict is ambiguous, and
            # ambiguity resolves against stopping.
            return {"allow": False, "failed_closed": True,
                    "why": "af-lead exited 0 but named no verdict"}
        return {"allow": True, "failed_closed": False,
                "why": "the repository reports a terminal verdict: "
                       + str(answer["verdict"])}
    return {"allow": False, "failed_closed": False,
            "why": "the repository says the factory is not done "
                   "(af-lead exit " + str(code) + ", verdict "
                   + str(answer.get("verdict")) + ")"}


def _self_test(repo_root=REPO_ROOT) -> int:
    """Show what the hook WOULD answer, and change nothing to do it."""
    answer = ask_the_repository(repo_root, record=False)
    call = decide(answer)
    managed = Path("C:/Program Files/ClaudeCode/managed-settings.json")
    installed = False
    if managed.is_file():
        try:
            installed = "Stop" in (json.loads(
                managed.read_text(encoding="utf-8")).get("hooks") or {})
        except (OSError, ValueError):
            installed = False
    print(json.dumps({
        "af_lead_reachable": answer.get("reachable"),
        "af_lead_exit_code": answer.get("exit_code"),
        "af_lead_verdict": answer.get("verdict"),
        "hook_would_allow_stop": call["allow"],
        "failed_closed": call["failed_closed"],
        "why": call["why"],
        "hook_installed_in_managed_settings": installed,
        "recorded_a_chronicle_row": answer.get("recorded", False),
        "note": "self-test only; nothing was installed or modified, and "
                "no chronicle row was written",
    }, indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="af-stop-gate",
                                     description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test(args.repo_root)

    call = decide(ask_the_repository(args.repo_root))
    # The harness reads this. `decision: block` refuses the stop and
    # feeds `reason` back to the assistant as the next instruction.
    print(json.dumps({
        "decision": "approve" if call["allow"] else "block",
        "reason": call["why"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
