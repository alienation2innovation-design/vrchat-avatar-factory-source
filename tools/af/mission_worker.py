"""One mission task, run in its own process: `python -m tools.af.mission_worker <spec.json> <repo>`.

Loads the handler the product's avatar-projects/<product>/mission.json names for the task's action ("module:function"), calls it with {repo, spec, config}, and writes result.json atomically
({schema, task_id, status done|failed|needs_human, detail, events[] (af-defect-record/2 events the DRIVER applies once), produced[]}).  A handler that raises is recorded as failed.  The driver
collects the result; a worker that dies before writing it is detected by the driver (pid + creation time) and relaunched with the next attempt revision."""
from __future__ import annotations

import importlib
import json
import os
import sys
import traceback
from pathlib import Path


def _write(path, doc):
    path = Path(path)
    tmp = path.with_suffix(".tmp.%d" % os.getpid())
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def main(argv=None):
    argv = argv or sys.argv[1:]
    spec_path, repo = Path(argv[0]), Path(argv[1])
    sys.path.insert(0, str(repo))
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    out = spec_path.parent / "result.json"
    try:
        from factory.avatar.livepreview import proc_start
        _write(spec_path.parent / "worker.json", {"pid": os.getpid(), "proc_start": proc_start(os.getpid())})        # identity first, so a driver that missed the launch can ADOPT this worker
    except Exception:                                                                         # noqa: BLE001
        pass
    cfgp = repo / "avatar-projects" / spec["product"] / "mission.json"
    cfg = json.loads(cfgp.read_text(encoding="utf-8")) if cfgp.is_file() else {}
    try:
        target = (cfg.get("handlers") or {}).get(spec["action"])
        if not target or target.count(":") != 1:
            raise RuntimeError("no handler for action %s in %s" % (spec["action"], cfgp))
        mod, fn = target.split(":")
        res = getattr(importlib.import_module(mod), fn)({"repo": repo, "spec": spec, "config": cfg})
        res = dict(res or {})                                    # no default status: a handler that reports nothing has not succeeded (the driver records it as no_progress / failed)
    except Exception as exc:                                                                  # noqa: BLE001
        res = {"status": "failed", "detail": "%s: %s" % (type(exc).__name__, exc), "trace": traceback.format_exc()[-1500:]}
    res.update({"schema": "af-mission-result/1", "task_id": spec["task_id"]})
    _write(out, res)
    return 0 if res.get("status") in ("done", "needs_human") else 1


if __name__ == "__main__":
    sys.exit(main())
