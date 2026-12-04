"""The ONE result shape every factory operation returns, whatever transport carried the call (schema `af-operation-result/1`).

    schema, operation, operation_id, avatar {product, avatar_id, tag}, candidate {sha256, tag, how}, stage, state, evidence [{path, sha256, kind}],
    preservation {ok (true/false/null), record, problems[]}, failure (null | {category, detail}), next_permitted [{operation, why}], summary

Those twelve keys are required and closed.  ONE optional key, `data`, carries an operation's own payload (the context document, a job record); nothing else is tolerated.
An envelope holds no timestamp, no transport name and no random id: the same call gives the same envelope through the CLI and through MCP.
`state` says what happened to THIS call; it is never a verdict on the avatar.  OK is not approval, and a candidate named here is the one RETAINED, never a rejected output."""
from __future__ import annotations

import hashlib
from pathlib import Path

SCHEMA = "af-operation-result/1"
KEYS = ("schema", "operation", "operation_id", "avatar", "candidate", "stage", "state", "evidence", "preservation", "failure", "next_permitted", "summary")
OPTIONAL_KEYS = ("data",)
STATES = ("OK", "REFUSED", "FAILED", "PENDING", "UNKNOWN")
FAILURE_CATEGORIES = ("POLICY_REFUSED", "WRONG_CANDIDATE", "STALE_EVIDENCE", "MISSING_ARTIFACT", "LEASE_HELD", "TRANSPORT_UNKNOWN_OUTCOME", "CAPABILITY_UNAVAILABLE", "WORKER_LOST", "REGRESSION_REJECTED",
                      "RESOURCE_SHORTAGE", "MISSING_SOURCE", "AMBIGUOUS_ANATOMY", "UNSUPPORTED", "VISUAL_UNAVAILABLE", "INTERNAL")
_SHAPES = {"avatar": ("product", "avatar_id", "tag"), "candidate": ("sha256", "tag", "how"), "preservation": ("ok", "record", "problems")}


def failure(category, detail):
    if category not in FAILURE_CATEGORIES:
        raise ValueError("%r is not a failure category" % (category,))
    return {"category": category, "detail": str(detail)}


def evidence(path, kind, sha256=None):
    """One evidence reference.  The sha256 is read from the file when it exists; a file that is absent is referenced with sha256 null (named, not vouched for)."""
    p = Path(str(path))
    if sha256 is None and p.is_file():
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        sha256 = h.hexdigest()
    return {"path": str(path).replace("\\", "/"), "sha256": sha256, "kind": kind}


def make(operation, operation_id, *, state, summary, avatar=None, candidate=None, stage=None, evidence=(), preservation=None, failure=None, next_permitted=(), data=None):
    """Build an envelope.  Sub-documents are completed to their exact shape; `data` is present only when the operation has a payload."""
    doc = {"schema": SCHEMA, "operation": operation, "operation_id": operation_id,
           "avatar": {k: (avatar or {}).get(k) for k in _SHAPES["avatar"]},
           "candidate": {k: (candidate or {}).get(k) for k in _SHAPES["candidate"]},
           "stage": stage, "state": state,
           "evidence": [{"path": e.get("path"), "sha256": e.get("sha256"), "kind": e.get("kind")} for e in evidence],
           "preservation": {"ok": (preservation or {}).get("ok"), "record": (preservation or {}).get("record"), "problems": list((preservation or {}).get("problems") or [])},
           "failure": ({"category": failure["category"], "detail": str(failure.get("detail") or "")} if failure else None),
           "next_permitted": [{"operation": n["operation"], "why": str(n.get("why") or "")} for n in next_permitted],
           "summary": str(summary)}
    if data is not None:
        doc["data"] = data
    return doc


def validate(doc):
    """What is wrong with an envelope ([] when it is one)."""
    if not isinstance(doc, dict):
        return ["an envelope is a JSON object"]
    out = ["missing key %s" % k for k in KEYS if k not in doc]
    out += ["unknown key %s" % k for k in doc if k not in KEYS and k not in OPTIONAL_KEYS]
    if out:
        return out
    if doc["schema"] != SCHEMA:
        out.append("schema is not %s" % SCHEMA)
    if doc["state"] not in STATES:
        out.append("state %r is not one of %s" % (doc["state"], ", ".join(STATES)))
    for name in ("operation", "operation_id", "summary"):
        if not isinstance(doc[name], str) or not doc[name]:
            out.append("%s must be a non-empty string" % name)
    for name, keys in _SHAPES.items():
        if not isinstance(doc[name], dict) or set(doc[name]) != set(keys):
            out.append("%s must hold exactly %s" % (name, ", ".join(keys)))
    if isinstance(doc["preservation"], dict) and set(doc["preservation"]) == set(_SHAPES["preservation"]):
        if doc["preservation"]["ok"] not in (True, False, None):
            out.append("preservation.ok is true, false or null")
        if not isinstance(doc["preservation"]["problems"], list):
            out.append("preservation.problems is a list")
    if not isinstance(doc["evidence"], list) or any(not isinstance(e, dict) or set(e) != {"path", "sha256", "kind"} for e in doc["evidence"]):
        out.append("evidence is a list of {path, sha256, kind}")
    if not isinstance(doc["next_permitted"], list) or any(not isinstance(n, dict) or set(n) != {"operation", "why"} for n in doc["next_permitted"]):
        out.append("next_permitted is a list of {operation, why}")
    f = doc["failure"]
    if f is not None and (not isinstance(f, dict) or set(f) != {"category", "detail"} or f.get("category") not in FAILURE_CATEGORIES):
        out.append("failure is null or {category, detail} with a category of the closed list")
    if doc["state"] in ("REFUSED", "FAILED", "UNKNOWN") and f is None:
        out.append("state %s names its failure" % doc["state"])
    if doc["state"] == "OK" and f is not None:
        out.append("state OK carries no failure")
    return out
