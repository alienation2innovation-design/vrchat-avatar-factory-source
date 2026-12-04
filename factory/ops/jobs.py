"""Operation identity and job lookup, on the records the executors ALREADY write.  There is no operations ledger and no index.

IDENTITY.  An operation id is a digest of what was asked: operation + canonical arguments + candidate.  The same request is the same operation however often, by whomever and over whatever
transport it is sent.  A caller's `request_id` is recorded beside it and finds the same job.
WHERE IT LIVES.
  repair    in the `af-finish-repair/1` job itself (`operation_id`, `request_id`), which factory.avatar.finish.run_repair binds into `<report>.execution.json` before the writer starts
            (PREPARED -> REFUSED | AWAITING_VERIFICATION | REPAIR_FAILED).  Found again by scanning those receipts under `<builds>/_missions/<product>/repairs/`, or directly when the request
            (and so its report path) is re-sent.  Neither key is part of an attempt's fingerprint.
  capture   in the `identity` the Unity runner (tools.runtime_probe.unity_run.run_project_job) writes into `run-manifest-<run id>.json`, and in the `operation` the Editor echoes into the
            capture's DONE.json.  Found again by scanning the manifests and markers of the avatar's captures folder.
STATE is never stored here: a repair's is factory.avatar.finish.reconcile_repair (receipt + artifacts + the Blender queue); a capture's is `capture_state` below (marker + manifest + outputs)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ID_KEYS = ("operation_id", "request_id")
CAPTURE_PREFIX = "ops-"


def _jload(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_identity(job):
    """A prepared job without the identity this layer adds: what was asked, the same before and after it was bound."""
    return {k: v for k, v in job.items() if k not in ID_KEYS} if isinstance(job, dict) else job


def args_digest(args):
    return hashlib.sha256(json.dumps({k: v for k, v in (args or {}).items() if k not in ("request_id", "owner_epoch")}, sort_keys=True, default=str).encode()).hexdigest()


def operation_id(operation, args, candidate_sha256=None):
    return "op-" + hashlib.sha256(("%s|%s|%s" % (operation, args_digest(args), candidate_sha256 or "")).encode()).hexdigest()[:16]


def builds(repo):
    from factory.supervisor.lease import builds_root
    return builds_root(repo)


# --------------------------------------------------------------------------- repairs: the receipts finish.run_repair writes
def repair_receipts(repo, product=None):
    base = builds(repo) / "_missions"
    roots = [base / product / "repairs"] if product else (sorted(d / "repairs" for d in base.iterdir() if d.is_dir()) if base.is_dir() else [])
    for root in roots:
        if root.is_dir():
            yield from sorted(root.rglob("*.execution.json"))


def repair_identity(job):
    """The operation id of a repair job: the one bound into it, else the same digest of its content -- so a receipt written before this interface existed, or by another dispatcher, has the
    same derivable identity."""
    return job.get("operation_id") or operation_id("finish-repair", {"job": strip_identity(job)}, job.get("candidate_sha256"))


def find_repairs(repo, ident, product=None):
    """[(receipt path, receipt)] of every repair whose bound job has `ident` as its operation id or its request id."""
    out = []
    for p in repair_receipts(repo, product):
        doc = _jload(p)
        job = (doc or {}).get("job") if isinstance(doc, dict) else None
        if isinstance(job, dict) and ident in (repair_identity(job), job.get("request_id")):
            out.append((p, doc))
    return out


# --------------------------------------------------------------------------- captures: the Unity runner's manifests and the Editor's completion markers
def capture_operation(region, op_id):
    """The `operation` of a capture run: it reaches the run manifest (identity.operation) and, through -afOperation, the DONE.json the Editor writes."""
    return "ops-inspect-%s/%s" % (region, op_id)


def manifests(folder):
    """The run manifests of one evidence folder, newest first."""
    docs = [(p, _jload(p)) for p in Path(folder).glob("run-manifest-*.json")]
    return sorted([(p, d) for p, d in docs if isinstance(d, dict)], key=lambda t: t[1].get("finished") or 0, reverse=True)


def find_captures(repo, ident):
    """[capture directory] of every capture whose run manifest identity, or whose DONE.json operation, carries `ident`."""
    out = []
    base = builds(repo) / "_avatar"
    for folder in sorted(base.glob("*/captures")) if base.is_dir() else []:
        for _, m in manifests(folder):
            i = m.get("identity") or {}
            if ident in (i.get("operation_id"), i.get("request_id")):
                for f in ((m.get("binding") or {}).get("files") or []):
                    d = Path(f["path"]).parent
                    if d.name.startswith(CAPTURE_PREFIX) and d not in out:
                        out.append(d)
        for d in sorted(folder.glob(CAPTURE_PREFIX + "*")):
            done = _jload(d / "DONE.json") if d.is_dir() else None
            if isinstance(done, dict) and str(done.get("operation") or "").endswith("/" + ident) and d not in out:
                out.append(d)
    return out


def capture_state(cap, fbx_sha256, operation=None):
    """{state, binding, missing[], problems[], run_id, manifest} of one capture directory, judged from what the Editor and the runner left.

      COMPLETE     the Editor's own marker says COMPLETED (exit 0) for exactly this exported model, the declared outputs and at least one image exist, and the runner's manifest for that run -- when it
                   exists -- says COMPLETED and BOUND.  `binding` is RUN_MANIFEST, or COMPLETION_MARKER when the runner died before it finalised its manifest (the Editor's marker and outputs stand
                   on their own: run id, candidate and operation were echoed by the Editor)
      INCOMPLETE   `missing` names exactly what is absent
      NOT_THIS     the directory holds a capture of another model or operation, or one the runner judged unbound: `problems` says which.  It is never used"""
    cap = Path(cap)
    out = {"state": "INCOMPLETE", "binding": None, "missing": [], "problems": [], "run_id": None, "manifest": None}
    done = _jload(cap / "DONE.json")
    if not isinstance(done, dict):
        out["missing"].append("the Editor's completion marker %s" % (cap / "DONE.json"))
    else:
        out["run_id"] = done.get("run_id")
        if done.get("status") != "COMPLETED" or done.get("exit_code") not in (0, None):
            out["problems"].append("the Editor's marker says %s (exit code %s)" % (done.get("status"), done.get("exit_code")))
        if done.get("candidate_sha256") != fbx_sha256:
            out["problems"].append("the marker is of another model (%s)" % str(done.get("candidate_sha256"))[:12])
        if operation and done.get("operation") not in (None, operation):
            out["problems"].append("the marker is of another operation (%s)" % done.get("operation"))
    if not (cap / "capture.json").is_file() or (cap / "capture.json").stat().st_size == 0:
        out["missing"].append("the capture listing %s" % (cap / "capture.json"))
    if not any(cap.rglob("*.png")):
        out["missing"].append("any image under %s" % cap)
    man = next(((p, m) for p, m in manifests(cap.parent) if out["run_id"] and m.get("run_id") == out["run_id"]), None)
    if man is not None:
        out["manifest"] = str(man[0]).replace("\\", "/")
        m = man[1]
        if m.get("status") != "COMPLETED" or (m.get("binding") or {}).get("status") != "BOUND":
            out["problems"].append("the runner's own manifest says %s / %s: %s" % (m.get("status"), (m.get("binding") or {}).get("status"), "; ".join((m.get("binding") or {}).get("problems") or [])[:300]))
        if m.get("candidate_sha256_before") != fbx_sha256 or m.get("candidate_sha256_after") != fbx_sha256:
            out["problems"].append("the runner's manifest binds another model")
    if out["problems"]:
        out["state"] = "NOT_THIS"
    elif not out["missing"]:
        out.update(state="COMPLETE", binding="RUN_MANIFEST" if man is not None else "COMPLETION_MARKER")
    return out
