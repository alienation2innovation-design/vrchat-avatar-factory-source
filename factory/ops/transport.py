"""Calling an operation across transports without ever running a mutation twice.

A transport is `send(operation, args) -> envelope`.  It raises `TransportError(sent=False)` when the request never left (the surface is not there) and `TransportError(sent=True)` when the
connection was lost or timed out AFTER the request was sent, which is the dangerous case: the job may be running or finished.

    capability unavailable   (not sent, or the surface answers CAPABILITY_UNAVAILABLE)  -> the next transport runs the SAME registered operation with the same arguments and request_id
    a refusal                (any other failure category, POLICY_REFUSED included)      -> returned as it is; it is never retried through another transport
    lost after sending       -> RECONCILE FIRST: ask `job-status` for the request_id.  A recorded job answers with its own state.  Only when no record carries the request id is the request sent
                                again (once, same request_id; the operation itself then reconciles by content before it launches anything).  When nothing can be asked, the result is TRANSPORT_UNKNOWN_OUTCOME and the mutation is NOT re-sent."""
from __future__ import annotations

import uuid

from factory.ops import envelope as E


class TransportError(Exception):
    def __init__(self, message, sent):
        super().__init__(message)
        self.sent = bool(sent)


def local(repo, read_only=False):
    """The in-process transport: exactly what the CLI runs."""
    from factory.ops import registry
    return lambda operation, args: registry.call(repo, operation, args, read_only=read_only)


def call_with_recovery(operation, args, transports, request_id=None):
    """Run `operation` through the first transport that has it (`transports`: [(name, send)], in preference order) and return ONE envelope."""
    args = dict(args or {})
    args.setdefault("request_id", request_id or "rq-" + uuid.uuid4().hex[:16])        # fixed BEFORE the first send, so every later send is the same request
    for i, (name, send) in enumerate(transports):
        try:
            doc = send(operation, args)
        except TransportError as exc:
            if not exc.sent:
                continue
            return _reconcile(operation, args, transports, name, exc)
        if (doc.get("failure") or {}).get("category") == "CAPABILITY_UNAVAILABLE" and i + 1 < len(transports):
            continue
        return doc
    return E.make(operation, args["request_id"], state="REFUSED", failure=E.failure("CAPABILITY_UNAVAILABLE", "no transport offers %s (%s)" % (operation, ", ".join(n for n, _ in transports) or "none configured")),
                  summary="%s could not be run on any transport; nothing ran" % operation)


def _reconcile(operation, args, transports, lost_on, exc):
    rid = args["request_id"]
    for name, send in transports:
        try:
            status = send("job-status", {"operation_id": rid})
        except TransportError:
            continue
        if (status.get("data") or {}).get("job_state") != "NOT_RECORDED":
            return status                                                               # the recorded job answers; nothing is sent again
        try:
            return send(operation, args)                                                # no record carries this request id: the same request is sent once more, and reconciles by content first
        except TransportError:
            break
    return E.make(operation, rid, state="UNKNOWN",
                  failure=E.failure("TRANSPORT_UNKNOWN_OUTCOME", "the request was sent on %s and the connection was lost (%s); its outcome could not be reconciled, and it was NOT sent again" % (lost_on, exc)),
                  next_permitted=[{"operation": "job-status", "why": "reconcile with operation id %s before any retry" % rid}],
                  summary="%s was sent and its outcome is unknown; reconcile with job-status before retrying" % operation)
