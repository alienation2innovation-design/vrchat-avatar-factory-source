"""Run one headless AFReview method in the manifest's Unity project through the shared runner (tools/runtime_probe/unity_run.py): waits (queues) for the capacity-1 Unity lease, refuses while any editor holds the
project, VERIFIES COMPILATION before launching (no Safe Mode dialog), watches the run, classifies the outcome from evidence.
    run_headless.py <Method> [--candidate FILE] [--expect OUTPUT]... [args...]
--candidate is the exact file the method consumes and each --expect a file it must write: the run is COMPLETED only when every expected file was written during THIS run and the candidate is unchanged
(unity_run.bind_outputs).  Without them a clean exit is EXITED_CLEAN_UNBOUND (a diagnostic, exit 1), never a completion."""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.af.unity_review.paths import REPO, PROJECT, WORK  # noqa: E402
from tools.runtime_probe import unity_run  # noqa: E402

method = sys.argv[1]
extra, candidate, expect = [], None, []
_it = iter(sys.argv[2:])
for _a in _it:
    if _a == "--candidate":
        candidate = next(_it)
    elif _a == "--expect":
        expect.append(next(_it))
    else:
        extra.append(_a)
log = WORK / f"unity-{method.split('.')[-1]}.log"
t = time.time()
res = unity_run.run_project_job(PROJECT, method, log, ["-afBridge", "AvatarFactory.Bridge.AFReview", "-afReviewOut", str(WORK / "out")] + extra, batch=os.environ.get("AF_GUI") != "1", timeout=1800,
                                repo=REPO, holder="unity-review:" + method, candidate=candidate, outputs=expect)
print(json.dumps({k: res[k] for k in ("status", "cause", "errors", "message", "exit_status", "binding") if k in res}, indent=1), flush=True)
print("seconds", round(time.time() - t, 1), flush=True)
sys.exit(0 if res.get("status") == "COMPLETED" else 1)
