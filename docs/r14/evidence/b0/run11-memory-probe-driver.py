# Driver: replay the EXACT strand_beside_skin level-3 remesh job that died in
# run 11, instrumented, in isolation from the host-side _evaluate.
#
# Reads the existing run 11 patches package READ-ONLY. Writes nothing into
# builds/_preserve/spike/20260913T084111Z. Holds the real writer lease via
# lb_qa.run_stage, so the Blender writer is leased and attested.
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

REPO = Path(r"C:\Projects\vrchat-avatar-factory")
SCRATCH = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools" / "af"))

PATCHES = REPO / "builds/_preserve/spike/20260913T084111Z/strand_beside_skin/level3/patches"
assert PATCHES.with_suffix(".npz").is_file(), PATCHES

run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
diag = SCRATCH / "diag" / run_id
diag.mkdir(parents=True, exist_ok=True)
out_jsonl = diag / "mem.jsonl"

job = {"schema": "af-preserve-blender-job/1", "action": "remesh", "repo_root": str(REPO),
       "source_sha256": "0" * 64,
       "inputs": {"patches": str(PATCHES)},
       "outputs": {"package": str(diag / "unused-remeshed")}}
jp = diag / "probe-job.json"
jp.write_text(json.dumps(job), encoding="utf-8", newline="\n")

os.environ["AF_PROBE_REPO"] = str(REPO)
os.environ["AF_PROBE_OUT"] = str(out_jsonl)
os.environ["AF_PROBE_CEILING_GIB"] = "12"
os.environ["AF_PROBE_AVAIL_FLOOR_GIB"] = "4"

from tools import lb_qa  # noqa: E402

print(f"probe run_id={run_id}", flush=True)
print(f"jsonl={out_jsonl}", flush=True)
started = time.time()
result = lb_qa.run_stage("preserve_remesh_probe", ["--job", str(jp)],
                         timeout=5400, stage_dir=SCRATCH / "stages", run_id=run_id)
elapsed = time.time() - started
summary = {"run_id": run_id, "elapsed_s": round(elapsed, 1),
           "ok": result.get("ok"), "returncode": result.get("returncode"),
           "jsonl": str(out_jsonl)}
(diag / "result.json").write_text(json.dumps({**summary, "result": {
    k: v for k, v in result.items() if k not in ("stdout", "stderr")}}, indent=2, default=str),
    encoding="utf-8", newline="\n")
(diag / "stdout.txt").write_text(str(result.get("stdout", "")), encoding="utf-8", newline="\n")
print(json.dumps(summary, indent=2), flush=True)
