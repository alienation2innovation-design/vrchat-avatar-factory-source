"""The factory operations bridge: a LOCALHOST-ONLY HTTP service over the SAME registry the CLI and the MCP server use (factory/ops/registry.py).  Studio's server binds to it.

    python -m factory.ops.service --repo <coordinating checkout> [--port 4318]

    GET  /health                         the checkout it serves, whether the factory is reachable, this bridge's session id
    GET  /prepared-operation             the configured descriptor, its exact subject, current blockers and existing request/executor evidence
    POST /prepared-operation             {} with X-AF-Prepared-Operation: <descriptor sha256>; submit exactly once or return existing evidence
    GET  /ops[?product=]                 every registered operation: argument schema, resume / cancel, and whether it is ENABLED here (with the reason when it is not)
    POST /ops/<operation>                {request_id, args, wait_s?} -> 202 {request_id, state: RUNNING} | 200 {state: DONE, envelope}.  One request id is one call, however often it is sent
    GET  /requests/<request_id>          the same record again (a reload or a reconnect): RUNNING, or DONE with the envelope
    GET  /jobs/<operation id|request id> job-status, from the executors' own records
    POST /jobs/<id>/resume               job-resume (state-changing: needs writable ownership)
    GET  /events?product=&after=         what was recorded since a cursor: Chronicle events (seq), repair receipts and Unity run manifests (file time).  Reading is idempotent
    GET  /ownership[?product=]           who holds writable Lead ownership (factory/ops/ownership.py)
    GET  /claude/status                  the Claude Code sign-in eligibility and whether model dispatch is enabled (factory/ops/claude_session.py); no model call, no secret
    POST /claude/requests                {request_id, prompt, resume?} -> one native Claude Code request (refused while dispatch is disabled)
    GET  /claude/requests/<id>[/events?after=]      its derived state / its stream from a cursor
    POST /claude/requests/<id>/decisions {decision_id, behavior: allow|deny}   a person's answer to a pending permission prompt
    POST /claude/requests/<id>/cancel    stop that request only

Every answer of an operation is the registry's envelope, unchanged: the same checks and the same refusals as the CLI and MCP.  READ-ONLY operations run.  STATE-CHANGING operations are
listed as data and run only while this bridge's session holds writable Lead ownership (the coordinating declaration names interface `studio` and this session, and an open plan exists);
then the mission's ownership epoch is claimed and passed as `owner_epoch`, so a Lead that takes ownership back fences this bridge out.  Otherwise they are answered with the registry's own
read-only refusal (CAPABILITY_UNAVAILABLE), with the ownership and the request attached as data for the Lead.  Nothing is queued and nothing is recorded: there is no ledger here.
The general request table lives in memory. A prepared operation additionally writes one exclusive acceptance receipt under builds/_studio/requests BEFORE dispatch; this preserves uncertainty
if the service dies before the executor leaves its own receipt. Existing executor records govern recovery. No reconnect retries a writer, and there is no scheduler or new job ledger.
Claude submission and permission allows also require this session's current writable declaration. Denial and cancellation remain available through Sessions' owned-process checks after handback.
Sessions also monitors its owned native process for ownership loss without a browser. This is a polling stop, not an atomic ownership fence around arbitrary native tools.
The service defaults to read-only qualification. --prepared-operation <descriptor.json> enables only that exact operation through its dedicated route; general HTTP mutations stay disabled.
Native editing, shell tools, hooks and other MCP servers stay disabled in both profiles. The native prepared tool calls this same service, with no model-controlled operation arguments.
Local only: it binds 127.0.0.1, requires a loopback Host and the header `X-AF-Ops-Bridge: 1` (which a web page cannot send across origins), and sends no CORS header."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.ops import claude_session as CS  # noqa: E402
from factory.ops import jobs as J  # noqa: E402
from factory.ops import ownership as OWN  # noqa: E402
from factory.ops import prepared as PREP  # noqa: E402
from factory.ops import envelope as E  # noqa: E402
from factory.ops import registry  # noqa: E402

HOST = re.compile(r"^(127\.0\.0\.1|localhost):\d+$")
MAX_BODY = 512 * 1024
MAX_REQUESTS = 100
PLAN_TTL_S = 180.0                                                # the LONGEST a status read reuses an active-mission derivation, and only while its input signature is unchanged; a mutation always derives afresh
CACHE_NOTE = "status display only: every state-changing call derives the mission afresh and never reads this cache"


def _stat(path):
    """(size, mtime ns) of one input, None when it does not exist.  Any other error propagates: an input that cannot be examined is not an unchanged input."""
    try:
        st = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None
    return (st.st_size, st.st_mtime_ns)


def _children(path):
    try:
        return sorted(os.listdir(path))
    except (FileNotFoundError, NotADirectoryError):
        return []


DISCOVERY_RETRY_S = 20.0                                          # how long a record whose candidate could NOT be found is reused: new discovery evidence (a pointer anywhere under builds/) is not watched, so it is re-derived this often and shown UNVERIFIED meanwhile


def git_head(repo):
    """[the .git entry, its HEAD].  A linked worktree's `.git` is a file `gitdir: <path>`; a relative path there is relative to the directory that CONTAINS the pointer,
    never to the process's working directory (audit 2026-11-12 O6-R4).  A pointer that cannot be read or does not name a directory raises OSError: it is not an unchanged input."""
    git = Path(repo) / ".git"
    if not git.is_file():
        return [git, git / "HEAD"]
    text = git.read_text(encoding="utf-8", errors="replace").strip()
    if not text.startswith("gitdir:") or not text[len("gitdir:"):].strip():
        raise OSError("%s is not a git worktree pointer (no `gitdir:` line): the checkout's HEAD cannot be located" % git)
    target = Path(text[len("gitdir:"):].strip())
    if not target.is_absolute():
        target = git.parent / target
    return [git, target / "HEAD"]


def mission_inputs(repo, builds=None):
    """The files the active-mission derivation (factory.avatar.active_mission.derive) joins, as paths: plan / writer receipts, the chronicles (lessons, authority, the operation
    ledger), the project packages (appearance policy, candidate rulings), the reference (appearance-target), identity and lesson-transfer contracts, the carrier-baseline policies,
    the live-preview ledgers (candidate discovery) and the checkout's HEAD.  Cheap: names only, no file is opened except the worktree pointer.  `builds` is the canonical builds
    root (the preview ledgers live there); the bridge resolves it once and always passes it.  Without it the preview ledgers are NOT part of the inventory."""
    from factory.chronicle import iteration as IT
    repo = Path(repo)
    out = []
    base = repo / IT.ROOT
    for product in _children(base):
        for child in _children(base / product):
            out += [base / product / child / "open.json", base / product / child / "close.json"]
        out.append(base / product)
    for top in ("chronicle", "avatar-projects"):
        for name in _children(repo / top):
            out.append(repo / top / name)
            out += [repo / top / name / f for f in _children(repo / top / name)]
    for d in (IT.REFERENCE_DIR, Path("contracts") / "identity", Path("contracts") / "lessons"):
        out.append(repo / d)
        out += [repo / d / f for f in _children(repo / d)]
    out += [repo / "contracts" / "carrier-baseline-policy.json", repo / "contracts" / "carrier-baseline-stage-policy.json"]
    if builds is not None:
        previews = Path(builds) / "_preview"
        out.append(previews)
        out += [previews / product / "ledger.jsonl" for product in _children(previews)]
    return out + git_head(repo)


def _named_inputs(repo, record):
    """(path, recorded version | None) of the files a derived record depends on beyond the shared inventory: every file the derivation recorded reading (`checked_files`: the
    candidate, the pointer that named it, the rank-1 target, the reference contract) with the version it read, and the files the record names by path."""
    out, seen = [], set()
    record = record if isinstance(record, dict) else {}

    def at(path):
        return Path(path) if Path(path).is_absolute() else Path(repo) / path
    for row in record.get("checked_files") or []:
        if isinstance(row, dict) and row.get("path"):
            was = None if row.get("size") is None else (row.get("size"), row.get("mtime_ns"))
            out.append((at(row["path"]), ("recorded", was)))
            seen.add(str(at(row["path"])))
    for key in ("candidate", "appearance_target", "reference_contract"):
        path = record.get(key).get("path") if isinstance(record.get(key), dict) else None
        if path and str(at(path)) not in seen:
            out.append((at(path), None))
    return out


def shared_signature(repo, builds=None):
    """sha256 over (path, size, mtime ns) of the shared mission inventory (`mission_inputs`).  Raises OSError when an input cannot be examined."""
    h = hashlib.sha256()
    for path in mission_inputs(repo, builds):
        h.update(("%s|%r|" % (path.as_posix(), _stat(path))).encode("utf-8"))
    return h.hexdigest()


def bound_signature(shared, repo, record, recorded=False):
    """One GIVEN shared signature bound to the files a record depends on.  With `recorded`, a file the derivation recorded reading contributes the version it READ instead of
    the version it has now.  The shared part is passed in, never sampled here: what a cache entry stores is the shared evidence taken BEFORE its derivation ran, so a later
    sample can never certify an older verdict (audit 2026-11-12 O6-R5)."""
    h = hashlib.sha256(("%s|" % shared).encode("utf-8"))
    for path, was in _named_inputs(repo, record):
        h.update(("%s|%r|" % (path.as_posix(), was[1] if (recorded and was) else _stat(path))).encode("utf-8"))
    return h.hexdigest()


def input_signature(repo, record=None, builds=None, recorded=False):
    """The signature of the mission's inputs AS THEY ARE NOW: the shared inventory alone (no record), or bound to the files `record` depends on.  Raises OSError when an input
    cannot be examined.  With `recorded`, see `bound_signature`."""
    shared = shared_signature(repo, builds)
    return shared if record is None else bound_signature(shared, repo, record, recorded)


class Problem(Exception):
    def __init__(self, status, error, **extra):
        super().__init__(error)
        self.status, self.body = status, {"error": error, **extra}


class Bridge:
    """The bridge's behaviour, independent of HTTP (the handler below only parses and replies)."""

    def __init__(self, repo, *, session=None, claude=None, read_only=True, prepared_operation=None):
        self.repo = Path(repo)
        self.read_only = bool(read_only or prepared_operation)
        self.prepared = PREP.Prepared(self.repo, prepared_operation) if prepared_operation else None
        self.session = session or "studio-" + uuid.uuid4().hex[:12]
        self.requests, self.lock, self.epochs = {}, threading.Lock(), {}
        self.epoch_of = {}
        self._plans = {}                                                 # product -> {at, derived_utc, record, signature, ttl, why}: a status read's cache, never a mutation's
        self._builds = None
        self._plan_lock = threading.Lock()                                               # product -> the hand-over (declaration timestamp) its cached epoch belongs to
        self.claude = claude if claude is not None else CS.Sessions(J.builds(self.repo) / "_studio" / "claude",
            read_only_repo=self.repo if self.read_only else None,
            ownership_check=lambda: self.ownership()["may_mutate"], single_flight=True)
        if self.prepared:
            self.claude.read_only_repo = self.repo
            self.claude.prepared_sha256 = self.prepared.sha256
            self.claude.prepared_subject = self.prepared.summary()["subject"]
            self.claude.prepared_check = lambda subject: self.prepared.revalidate(subject)

    def factory_problem(self):
        """None, or why the factory executor cannot be reached from here (a missing checkout is not an empty one)."""
        if not self.repo.is_dir():
            return "the factory checkout %s does not exist" % self.repo
        if not (self.repo / "avatar-projects").is_dir() or not (self.repo / "factory" / "ops").is_dir():
            return "%s is not a factory checkout with the operations layer (avatar-projects/ and factory/ops/ are required)" % self.repo
        return None

    def health(self):
        return {"ok": self.factory_problem() is None, "factory": {"repo": str(self.repo).replace("\\", "/"), "problem": self.factory_problem()}, "session": self.session,
                "operations": list(registry.operations()), "schema": "af-ops-bridge/1", "read_only": self.read_only,
                "prepared_operation": self.prepared_status()}

    def ownership(self, product=None, plan=False, fresh=False):
        """`fresh` re-derives the product's active mission (about 20 s on the real checkout) and is what EVERY mutation uses.  A status read may reuse a derivation, and only one that
        is younger than PLAN_TTL_S AND whose input signature (plan receipts, chronicles, project packages, target / identity / lesson contracts, HEAD, the candidate and target files it
        named) is unchanged; the answer says which it was (`plan.cache`).  When the inputs cannot be examined, or moved while the mission was derived, the status read grants nothing."""
        return OWN.lead_ownership(self.repo, product, interface="studio", session=self.session, plan=plan, derive=None if fresh else self._derive_cached)

    def _signature(self, record=None, recorded=False):
        """(signature, None) or (None, why): an input that cannot be examined is reported, never treated as unchanged."""
        try:
            if self._builds is None:
                self._builds = J.builds(self.repo)                        # resolved once: the canonical builds root does not move while this bridge runs
        except Exception as exc:  # noqa: BLE001 - a builds root that cannot be resolved means the preview ledgers cannot be examined: unverified, never "unchanged"
            return None, "the canonical builds root cannot be resolved (%s: %s)" % (type(exc).__name__, str(exc)[:120])
        try:
            return input_signature(self.repo, record, self._builds, recorded), None
        except OSError as exc:
            return None, "%s: %s" % (type(exc).__name__, str(exc)[:160])

    def _derive_cached(self, repo, product=None, **kw):
        """Single flight: concurrent status reads share one derivation (it is CPU-bound and stalls the whole process for about 20 s on the real checkout).
        A cached record is reused only while the signature of its inputs is the one it was derived under (audit 2026-11-12 O6: a changed target, candidate, plan, lesson or authority
        is reflected by the NEXT status read, not PLAN_TTL_S later).  The check is a few hundred stat calls; the derivation runs only when something moved or the record expired.

        What is stored describes the evidence the record was derived FROM: the shared signature sampled before the derivation (never one sampled afterwards, O6-R5), bound to the
        file versions the derivation itself recorded reading (`checked_files`, O6-R2): a candidate, pointer or target that moved after it was read is
        not the one the record judged, so the record is shown UNVERIFIED and not stored.  A record the derivation marked as built on unreadable evidence (`unreadable_inputs`,
        O6-R1) is never stored: the next read derives again, so it recovers as soon as the file can be read.  A record whose candidate could not be found depends on evidence that
        does not exist yet (O6-R3): it is reused for DISCOVERY_RETRY_S at most and always shown UNVERIFIED."""
        from factory.avatar import active_mission as AM

        def tag(record, source, verified, derived_utc, age=0.0, why=None):
            cache = {"source": source, "inputs": "UNCHANGED" if verified else "UNVERIFIED", "verified": verified, "derived_utc": derived_utc, "age_s": round(age, 1),
                     "basis": "size and modification time of the mission's input files and of the files the derivation read; a status read does not re-hash file bytes", "note": CACHE_NOTE}
            return {**record, "cache": {**cache, "why": why} if why else cache}

        with self._plan_lock:
            hit = self._plans.get(product)
            if hit:
                age = time.time() - hit["at"]
                sig, _ = self._signature(hit["record"])
                if 0 <= age < hit["ttl"] and sig is not None and sig == hit["signature"]:
                    return tag(hit["record"], "CACHED", hit["why"] is None, hit["derived_utc"], age, hit["why"])
                self._plans.pop(product, None)                            # expired, changed or unexaminable: the old record is never shown again
            before, why = self._signature()
            got = AM.derive(repo, product=product, **kw)
            derived_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            if not isinstance(got, dict):
                return got
            if before is None:
                return tag(got, "DERIVED_NOW", False, derived_utc, why="a mission input could not be examined (%s)" % why)
            after, why = self._signature()
            if after is None:
                return tag(got, "DERIVED_NOW", False, derived_utc, why="a mission input could not be examined (%s)" % why)
            if before != after:
                return tag(got, "DERIVED_NOW", False, derived_utc, why="the mission's inputs changed while it was being derived")
            if got.get("unreadable_inputs"):
                return tag(got, "DERIVED_NOW", False, derived_utc, why="the derivation could not read evidence it needs (%s)" % "; ".join(str(x) for x in got["unreadable_inputs"])[:300])
            # PUBLICATION (O6-R5).  `before` is the shared evidence sampled before the derivation ran, and `after` proved it did not move while it ran.  What is stored is
            # `before` bound to the versions the derivation READ: the shared inventory is NOT sampled again here.  A shared input that moves from now on (even before this
            # entry is stored) makes the next read's signature differ from the stored one, so a newer sample can never certify this older verdict.
            try:
                read = bound_signature(before, self.repo, got, recorded=True)    # the versions the derivation READ ...
                now = bound_signature(before, self.repo, got)                    # ... and the versions those files have NOW (named files only)
            except OSError as exc:
                return tag(got, "DERIVED_NOW", False, derived_utc, why="a file the mission names could not be examined (%s: %s)" % (type(exc).__name__, str(exc)[:160]))
            if read != now:
                return tag(got, "DERIVED_NOW", False, derived_utc, why="a file the derivation read (candidate, pointer, target or contract) changed after it was read: this record did not judge the file as it is now")
            unfound = ("the candidate was not found by the recorded evidence, and new discovery evidence is not watched: re-derived within %d s" % DISCOVERY_RETRY_S) if got.get("discovery_incomplete") else None
            self._plans[product] = {"at": time.time(), "derived_utc": derived_utc, "record": got, "signature": read, "ttl": DISCOVERY_RETRY_S if unfound else PLAN_TTL_S, "why": unfound}
            return tag(got, "DERIVED_NOW", unfound is None, derived_utc, why=unfound)

    def claude_status(self):
        """Eligibility is necessary but insufficient: this bridge must hold the writable declaration too."""
        own = self.ownership()
        status = {**self.claude.status(), "ownership_enforced": True, "ownership": own, "prepared_operation": self.prepared_status()}
        if not own["may_mutate"]:
            status["dispatch_enabled"] = False
            status["problems"] = [*status.get("problems", []), {"code": "OWNERSHIP_REQUIRED", "detail": "; ".join(own["why"]) or "writable Lead ownership is not held by this Studio session"}]
        return status

    def prepared_status(self):
        """Pure reads: descriptor, current authority, and the executor's own job receipt."""
        if self.prepared is None:
            return {"configured": False, "enabled": False, "blocked_reason": "No prepared operation is configured."}
        p = self.prepared
        result = {**p.summary(), "enabled": False, "blocked_reason": None, "request": None, "job": None}
        try:
            self._validate_prepared()
            result["enabled"] = True
        except (OSError, ValueError, TypeError, KeyError) as exc:
            result["blocked_reason"] = str(exc)
        try:
            rec = self.requests.get(p.request_id)
            if rec is None or rec.get("_recovered"):
                rec = self._recover_prepared() or rec
            result["request"] = self._public(rec) if rec else None
            if rec and result["enabled"]:
                result["enabled"] = False
                result["blocked_reason"] = "This operation was already accepted. Reconnect to its existing request and executor evidence; it will not dispatch again."
            if p.receipt().is_file():
                result["job"] = self._prepared_job()
        except (OSError, ValueError, TypeError, KeyError) as exc:
            result["blocked_reason"] = result["blocked_reason"] or str(exc)
            result["enabled"] = False
        return result

    def _validate_prepared(self):
        p = self.prepared
        p.revalidate()
        own = self.ownership(p.doc["subject"]["product"], plan=True)
        if not own["may_mutate"]:
            raise ValueError("; ".join(own["why"]))
        if self.factory_problem():
            raise ValueError(self.factory_problem())
        if p.has_artifacts() and not p.receipt().is_file() and not p.acceptance_path().exists():
            raise ValueError("Prepared outputs exist without an executor receipt; outcome is unknown and this service will not retry.")

    def _recover_prepared(self):
        """Return a request from existing artifacts. Never accept, reconcile, or launch."""
        p = self.prepared
        if p is None or p.problem:
            return None
        path = p.acceptance_path()
        if not path.exists() and not p.receipt().exists():
            return None
        saved = J._jload(path)
        saved = saved if isinstance(saved, dict) else {}
        record = saved.get("request")
        expected = {"request_id": p.request_id, "operation": p.doc["operation"], "args_sha256": J.args_digest(p.args()), "operation_id": p.operation_id, "state": "DONE"}
        valid_record = isinstance(record, dict) and all(record.get(k) == v for k, v in expected.items())
        if valid_record:
            envelope = record.get("envelope")
            valid_record = ((envelope is None and isinstance(record.get("error"), dict)) or
                            (not E.validate(envelope) and envelope["operation_id"] == p.operation_id and envelope["operation"] == p.doc["operation"]))
        doc = None
        if p.receipt().is_file():
            doc = self._prepared_job()
        elif saved.get("schema") == "af-studio-prepared-request/1" and saved.get("descriptor_sha256") == p.sha256 and saved.get("state") == "DONE" and valid_record:
            return record
        resolved = OWN.request_resolution(self.repo, p.request_id) if doc is None else None
        if resolved is not None:
            # An explicit, recorded disposition of an accepted request that never reached the launch step.  It is not an outcome of the repair and it never dispatches.
            doc = E.make(p.doc["operation"], p.operation_id, state="REFUSED", stage="RESOLVED_NOT_LAUNCHED",
                         summary="This prepared request was accepted and never launched. %s resolved it explicitly (%s). Nothing ran, nothing is inferred, and this descriptor will not "
                                 "dispatch: another attempt is a new prepared operation." % (resolved.get("by"), resolved.get("reason")),
                         failure=E.failure("TRANSPORT_UNKNOWN_OUTCOME", "accepted, no launch registration, no executor receipt; explicitly resolved %s" % resolved.get("at_utc")),
                         evidence=[E.evidence(path, "studio-request")])
        if doc is None:
            doc = E.make(p.doc["operation"], p.operation_id, state="UNKNOWN", stage="ACCEPTED_OUTCOME_UNKNOWN",
                         summary="This prepared request was accepted, but no executor receipt establishes its outcome. No automatic retry is permitted.",
                         failure=E.failure("TRANSPORT_UNKNOWN_OUTCOME", "Reconnect to existing executor records or have the coordinating Lead diagnose the accepted request; this descriptor will not dispatch again."),
                         evidence=[E.evidence(path, "studio-request")])
        return {"request_id": p.request_id, "operation": p.doc["operation"], "args_sha256": J.args_digest(p.args()), "state": "DONE", "operation_id": p.operation_id, "envelope": doc}

    def _prepared_job(self):
        """Read the exact executor receipt, validating content rather than claimed ids."""
        from factory.ops import operations as OPS
        p = self.prepared
        def unknown(detail, category="TRANSPORT_UNKNOWN_OUTCOME"):
            return E.make(p.doc["operation"], p.operation_id, state="UNKNOWN", stage="ACCEPTED_OUTCOME_UNKNOWN",
                          summary="The prepared request has executor evidence, but its exact outcome is unverified. Nothing will be retried.",
                          failure=E.failure(category, detail), evidence=[E.evidence(p.receipt(), "receipt")])
        try:
            raw = p.receipt().read_bytes()
            receipt = json.loads(raw)
            bound = receipt.get("job") if isinstance(receipt, dict) else None
            if not isinstance(bound, dict):
                return unknown("The executor receipt is incomplete or unreadable; it cannot establish an outcome.")
            stripped = J.strip_identity(bound)
            actual_id = J.operation_id(p.doc["operation"], {"job": stripped}, stripped.get("candidate_sha256"))
            if stripped != p.doc["args"]["job"] or actual_id != p.operation_id or bound.get("operation_id", p.operation_id) != p.operation_id:
                return unknown("The executor receipt's embedded job differs from the immutable prepared operation; claimed execution ids are not evidence of identity.", "WRONG_CANDIDATE")
            if receipt.get("output_path") is not None and p.at(receipt["output_path"]).resolve() != p.at(p.declared_output()).resolve():
                return unknown("The executor receipt names an output outside the immutable prepared job.", "WRONG_CANDIDATE")
            if p.doc["operation"] == "controller-repair" and receipt.get("output_sha256") is not None and receipt["output_sha256"] != stripped["candidate_sha256"]:
                return unknown("The executor receipt says the Blender bytes differ from the parent; a controller repair keeps them byte-identical.", "WRONG_CANDIDATE")
            # Use the existing read-only executor reconciler on THIS path, avoiding
            # an unrelated receipt elsewhere that claims the same operation id.
            doc = (OPS._controller_job_envelope(self.repo, p.doc["operation"], p.receipt()) if p.doc["operation"] == "controller-repair"
                   else OPS._repair_job_envelope(self.repo, p.doc["operation"], p.receipt(), adopt=False))
            if p.receipt().read_bytes() != raw:
                return unknown("The executor receipt changed during this read; reconnect for current evidence.")
            if doc["candidate"]["sha256"] != p.doc["subject"]["candidate"]["sha256"] or doc["avatar"]["product"] != p.doc["subject"]["product"] or doc["operation_id"] != p.operation_id:
                return unknown("The executor result does not match the prepared candidate and operation.", "WRONG_CANDIDATE")
            return {**doc, "avatar": {**doc["avatar"], "avatar_id": p.doc["args"]["avatar"]}}
        except (OSError, ValueError, TypeError, KeyError) as exc:
            return unknown("The executor receipt cannot be verified (%s)." % type(exc).__name__)

    def _require_prepared(self, digest):
        if not self.prepared or digest != self.prepared.sha256:
            raise Problem(409, "the prepared descriptor hash is missing or differs from this service", code="PREPARED_MISMATCH")
        try:
            self._validate_prepared()
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise Problem(409, str(exc), code="PREPARED_BLOCKED", prepared_operation=self.prepared_status()) from exc
        return self.prepared

    def submit_prepared(self, body, digest, wait_s=0.0):
        """Only the descriptor supplies arguments. Reconnects consult receipts, never retry a writer."""
        if body != {}:
            raise Problem(400, "run-prepared-operation accepts an empty object only", code="PREPARED_ARGUMENTS")
        p = self._require_prepared(digest)
        with self.lock:
            rec = self.requests.get(p.request_id)
            if rec is None:
                recovered = self._recover_prepared()
                rec = {**(recovered or {"request_id": p.request_id, "operation": p.doc["operation"], "args_sha256": J.args_digest(p.args()),
                    "state": "RUNNING", "operation_id": p.operation_id, "envelope": None}), "_done": threading.Event()}
                if recovered:
                    rec["_recovered"] = True
                    rec["_done"].set()
                else:
                    try:
                        p.accept(self._public(rec))
                    except FileExistsError:
                        rec.update(self._recover_prepared())
                        rec["_recovered"] = True
                        rec["_done"].set()
                    else:
                        self.requests[p.request_id] = rec
                        threading.Thread(target=self._run_prepared, args=(rec, digest), daemon=True).start()
                self.requests[p.request_id] = rec
        if wait_s:
            rec["_done"].wait(min(float(wait_s), 300.0))
        return (200 if rec["state"] == "DONE" else 202), self.request(p.request_id)

    def _run_prepared(self, rec, digest):
        try:
            p = self._require_prepared(digest)  # recheck after thread scheduling, before claiming authority
            doc = self._call_mutation(p.doc["operation"], p.args())
            if p.receipt().is_file():
                doc = self._prepared_job()  # validate the actual receipt before exposing the first result too
        except Problem as exc:
            doc = None
            rec["error"] = exc.body
        except BaseException as exc:  # noqa: BLE001 - uncertainty is a result, never a retry
            doc = None
            rec["error"] = {"error": "%s: %s" % (type(exc).__name__, exc)}
        rec["envelope"] = doc
        rec["state"] = "DONE"
        try:
            self.prepared.completed(self._public(rec))
        except OSError as exc:
            rec["persistence_error"] = type(exc).__name__  # acceptance remains durable; executor records still govern recovery
        rec["_done"].set()

    def require_claude_ownership(self):
        """Re-read ownership before dispatch or allow; a previous status response is not authority."""
        own = self.ownership()
        if not own["may_mutate"]:
            raise Problem(409, "; ".join(own["why"]) or "writable Lead ownership is not held by this Studio session", code="OWNERSHIP_REQUIRED", ownership=own)

    def operations(self, product=None):
        own = self.ownership(product, plan=bool(product))                 # for a named product the listing joins its mission too (the cached status read): a writer is never listed as enabled under a plan that is not CURRENT
        ops = registry.operations()
        rows = []
        for cap in registry.capabilities():
            op = ops[cap["operation"]]
            enabled = (not op.mutating) or (own["may_mutate"] and not self.read_only)
            rows.append({**cap, "summary": op.summary, "arguments": registry.json_schema(op), "enabled": enabled,
                         "why_disabled": None if enabled else ("Studio is in read-only qualification" if self.read_only else "; ".join(own["why"]) or "writable Lead ownership is not held by this Studio session")})
        return {"operations": rows, "ownership": own, "session": self.session}

    def _product(self, name, args):
        from factory.ops import operations as OPS
        if args.get("product"):
            return args["product"]
        if name == "finish-repair":
            job, _ = OPS._load_json(self.repo, args.get("job"))
            return (job or {}).get("product") if isinstance(job, dict) else None
        if args.get("avatar"):
            return OPS._resolve(self.repo, args["avatar"])["product"]
        if args.get("operation_id"):
            found = J.find_repairs(self.repo, args["operation_id"])
            return ((found[-1][1].get("job") or {}).get("product")) if found else None
        return None

    def call(self, name, args):
        """One registered operation through `registry.call`, with the ownership rule for a state-changing one."""
        problem = self.factory_problem()
        if problem:
            raise Problem(503, problem, code="MISSING_EXECUTOR")
        op = registry.operations().get(name)
        if op is None or not op.mutating:
            return registry.call(self.repo, name, args)
        if self.read_only:
            return registry.call(self.repo, name, args, read_only=True)
        return self._call_mutation(name, args)

    def _call_mutation(self, name, args):
        """Shared service-owned authority path; callers cannot choose its epoch."""
        op = registry.operations()[name]
        own = self.ownership(fresh=True)
        product = None
        if own["may_mutate"]:                                             # the cheap part holds: now the product, its open plan and the epoch
            product = self._product(name, args)
            own = self.ownership(product, plan=True, fresh=True) if product else {**own, "may_mutate": False, "why": ["the product of this request could not be determined, so no ownership epoch can be claimed"]}
        if not own["may_mutate"]:
            doc = registry.call(self.repo, name, args, read_only=True)    # the registry's own read-only refusal, unchanged
            doc["data"] = {"ownership": own, "request": {"operation": name, "args_sha256": J.args_digest(args), "request_id": args.get("request_id"),
                                                         "note": "shown for the coordinating Lead; it is not queued and not recorded anywhere"}}
            return doc
        with self.lock:
            # An epoch is good for ONE hand-over only: after a hand-back and a new hand-over the old epoch is fenced, so it is claimed afresh (never reused, never re-claimed while denied).
            declared = own["holder"]["declared"]
            if self.epoch_of.get(product) != declared:
                self.epochs.pop(product, None)
            if product not in self.epochs:
                self.epochs[product] = OWN.claim_epoch(self.repo, product, interface="studio", session=self.session)
                self.epoch_of[product] = declared
            epoch = self.epochs[product]
        if epoch is None:
            doc = registry.call(self.repo, name, args, read_only=True)
            doc["data"] = {"ownership": {**own, "may_mutate": False, "why": ["a live mission owner holds the ownership epoch of %s; nothing is taken over" % product]}}
            return doc
        if any(a.name == "owner_epoch" for a in op.args):
            args = {**args, "owner_epoch": epoch}
        if self.prepared:
            self.prepared.revalidate()
        # Claiming an epoch can block. Re-read the declaration and plan after
        # that boundary and candidate hashing: a handback must prevent launch.
        own = self.ownership(product, plan=True, fresh=True)
        if not own["may_mutate"]:
            doc = registry.call(self.repo, name, args, read_only=True)
            doc["data"] = {"ownership": own}
            return doc
        # The operation's own launch step repeats the authority check INSIDE the mission's owner lock, together with its launch registration: a handover that lands after the
        # re-read above still refuses this call there.  The acting interface is set here by the service; a caller cannot name it.
        with OWN.acting_as("studio", self.session):
            return registry.call(self.repo, name, args)

    def submit(self, name, args, request_id, wait_s=0.0):
        """(http status, record).  The same request id with the same arguments is the same call; with other arguments it is refused."""
        if not isinstance(request_id, str) or not CS.ID.match(request_id):
            raise Problem(400, "request_id is required (letters, digits, dot, dash, underscore)")
        if self.prepared and request_id == self.prepared.request_id:
            raise Problem(409, "this request id is reserved for the immutable prepared operation", code="PREPARED_MISMATCH")
        if not isinstance(args, dict):
            raise Problem(400, "args is a JSON object")
        args = {**args, "request_id": request_id}
        digest = J.args_digest({"operation": name, **args})
        with self.lock:
            rec = self.requests.get(request_id)
            if rec is not None and rec["args_sha256"] != digest:
                raise Problem(409, "request_id %s was already used for another call" % request_id)
            if rec is None:
                if len(self.requests) >= MAX_REQUESTS:
                    for k in [k for k, v in self.requests.items() if v["state"] == "DONE"][:MAX_REQUESTS // 2]:
                        del self.requests[k]
                rec = self.requests[request_id] = {"request_id": request_id, "operation": name, "args_sha256": digest, "state": "RUNNING", "operation_id": None, "envelope": None, "_done": threading.Event()}
                threading.Thread(target=self._run, args=(rec, name, args), daemon=True).start()
        if wait_s:
            rec["_done"].wait(min(float(wait_s), 300.0))
        return (200 if rec["state"] == "DONE" else 202), self._public(rec)

    def _run(self, rec, name, args):
        try:
            doc = self.call(name, args)
        except Problem as exc:
            doc = None
            rec["error"] = exc.body
        except BaseException as exc:  # noqa: BLE001 - a call that died is reported as such, never left RUNNING for ever
            doc = None
            rec["error"] = {"error": "%s: %s" % (type(exc).__name__, exc)}
        rec["envelope"], rec["operation_id"] = doc, (doc or {}).get("operation_id")
        rec["state"] = "DONE"
        rec["_done"].set()

    @staticmethod
    def _public(rec):
        return {k: v for k, v in rec.items() if not k.startswith("_")}

    def request(self, request_id):
        rec = self.requests.get(request_id)
        if (rec is None or rec.get("_recovered")) and self.prepared and request_id == self.prepared.request_id:
            rec = self._recover_prepared() or rec
        if rec is None:
            raise Problem(404, "no call %s is known to this bridge process (it keeps calls in memory only). A state-changing job is found again from its executor's records: GET /jobs/%s" % (request_id, request_id),
                          code="NOT_IN_MEMORY")
        return self._public(rec)

    def events(self, product, after=None, limit=200):
        return events(self.repo, product, after, limit)


def events(repo, product, after=None, limit=200):
    """{events[], next_after}: what the existing records gained since the cursor `after` ("<chronicle seq>.<file time ns>"; none = the most recent).  Derived on every read:
    Chronicle events by their own seq; repair receipts and Unity run manifests by file modification time.  A reader that reconnects passes the cursor it last got and misses nothing."""
    repo = Path(repo)
    m = re.match(r"^(\d+)\.(\d+)$", str(after or ""))
    seq0, t0 = (int(m.group(1)), int(m.group(2))) if m else (None, None)
    out, seq_max, t_max = [], seq0 or 0, t0 or 0
    log = repo / "chronicle" / str(product) / "events.jsonl"
    rows = []
    if log.is_file():
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r.get("seq"), int):
                rows.append(r)
    seq_max = max([seq_max] + [r["seq"] for r in rows])
    for r in (rows[-40:] if seq0 is None else [r for r in rows if r["seq"] > seq0]):
        out.append({"source": "chronicle", "seq": r["seq"], "at": r.get("timestamp_utc"), "type": r.get("event_type"), "stage": r.get("stage"), "status": r.get("status"), "region": r.get("region"), "run_id": r.get("run_id")})
    files = []
    for p in J.repair_receipts(repo, product):
        files.append((p.stat().st_mtime_ns, "repair-receipt", p))
    base = J.builds(repo) / "_avatar"
    for p in (base.glob("%s-ship-*/captures/run-manifest-*.json" % product) if base.is_dir() else []):
        files.append((p.stat().st_mtime_ns, "run-manifest", p))
    files.sort()
    t_max = max([t_max] + [t for t, _, _ in files])
    for t, kind, p in (files[-40:] if t0 is None else [f for f in files if f[0] > t0]):
        doc = J._jload(p) or {}
        if kind == "repair-receipt":
            job = doc.get("job") or {}
            out.append({"source": kind, "at_ns": t, "path": str(p).replace("\\", "/"), "operation_id": J.repair_identity(job) if job else None, "request_id": job.get("request_id"), "state": doc.get("state"),
                        "defect_id": job.get("defect_id"), "method": job.get("method"), "candidate_sha256": job.get("candidate_sha256")})
        else:
            ident = doc.get("identity") or {}
            out.append({"source": kind, "at_ns": t, "path": str(p).replace("\\", "/"), "operation_id": ident.get("operation_id"), "request_id": ident.get("request_id"), "state": doc.get("status"), "run_id": doc.get("run_id"),
                        "candidate_sha256": doc.get("candidate_sha256_before")})
    return {"product": product, "events": out[:limit], "next_after": "%d.%d" % (seq_max, t_max)}


def make_handler(bridge):
    class Handler(BaseHTTPRequestHandler):
        server_version = "af-ops-bridge/1"

        def log_message(self, fmt, *a):                                  # quiet: nothing about a request is written anywhere
            pass

        def _reply(self, status, doc):
            body = json.dumps(doc, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _guard(self, post):
            if self.client_address[0] not in ("127.0.0.1", "::1") or not HOST.match(self.headers.get("Host") or ""):
                raise Problem(403, "local callers only")
            if self.headers.get("X-AF-Ops-Bridge") != "1":
                raise Problem(403, "the X-AF-Ops-Bridge header is required")
            if post and (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
                raise Problem(415, "application/json is required")

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                raise Problem(413, "the request is too large")
            try:
                doc = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            except ValueError:
                raise Problem(400, "the body is not JSON")
            if not isinstance(doc, dict):
                raise Problem(400, "the body is a JSON object")
            return doc

        def _route(self, method):
            url = urlparse(self.path)
            parts = [p for p in url.path.split("/") if p]
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            self._guard(method == "POST")
            body = self._body() if method == "POST" else {}
            if method == "GET" and parts == ["health"]:
                return 200, bridge.health()
            if method == "GET" and parts == ["ops"]:
                return 200, bridge.operations(q.get("product"))
            if method == "GET" and parts == ["prepared-operation"]:
                return 200, bridge.prepared_status()
            if method == "POST" and parts == ["prepared-operation"]:
                return bridge.submit_prepared(body, self.headers.get("X-AF-Prepared-Operation"))
            if method == "POST" and len(parts) == 2 and parts[0] == "ops":
                return bridge.submit(parts[1], body.get("args") or {}, body.get("request_id"), body.get("wait_s") or 0)
            if method == "GET" and len(parts) == 2 and parts[0] == "requests":
                return 200, bridge.request(parts[1])
            if method == "GET" and len(parts) == 2 and parts[0] == "jobs":
                return 200, bridge.call("job-status", {"operation_id": parts[1]})
            if method == "POST" and len(parts) == 3 and parts[0] == "jobs" and parts[2] == "resume":
                return 200, bridge.call("job-resume", {"operation_id": parts[1]})
            if method == "GET" and parts == ["events"]:
                if not q.get("product"):
                    raise Problem(400, "product is required")
                return 200, bridge.events(q["product"], q.get("after"))
            if method == "GET" and parts == ["ownership"]:
                return 200, bridge.ownership(q.get("product"), plan=bool(q.get("product")))
            if parts[:1] == ["claude"]:
                return self._claude(method, parts[1:], q, body)
            raise Problem(404, "unknown bridge route")

        def _claude(self, method, parts, q, body):
            try:
                if method == "GET" and parts == ["status"]:
                    return 200, bridge.claude_status()
                if method == "POST" and parts == ["requests"]:
                    bridge.require_claude_ownership()
                    if not isinstance(body.get("subject"), dict):
                        raise CS.Refused("WRONG_CANDIDATE", "Studio must supply its structured avatar selection")
                    return 202, bridge.claude.submit(body.get("request_id"), body.get("prompt") or "", resume=body.get("resume"), cwd=bridge.repo, subject=body["subject"])
                if method == "GET" and len(parts) == 2 and parts[0] == "requests":
                    return 200, bridge.claude.state(parts[1])
                if method == "GET" and len(parts) == 3 and parts[0] == "requests" and parts[2] == "events":
                    return 200, bridge.claude.events(parts[1], q.get("after") or 0)
                if method == "POST" and len(parts) == 3 and parts[0] == "requests" and parts[2] == "decisions":
                    if body.get("behavior") == "allow":
                        bridge.require_claude_ownership()
                    return 200, bridge.claude.decide(parts[1], body.get("decision_id"), body.get("behavior"), body.get("message"))
                if method == "POST" and len(parts) == 3 and parts[0] == "requests" and parts[2] == "cancel":
                    rec = bridge.claude.cancel(parts[1])
                    if bridge.prepared:
                        rec = {**rec, "factory_work": bridge.prepared_status(), "cancellation_scope": "native_claude_only"}
                    return 200, rec
            except CS.Refused as exc:
                status = {"NO_SUCH_REQUEST": 404, "NO_SUCH_DECISION": 404, "BAD_REQUEST": 400, "REQUEST_ID_REUSED": 409}.get(exc.code, 409)
                raise Problem(status, exc.detail, code=exc.code, **({"eligibility": exc.eligibility} if exc.eligibility else {}))
            raise Problem(404, "unknown bridge route")

        def _handle(self, method):
            try:
                status, doc = self._route(method)
            except Problem as exc:
                status, doc = exc.status, exc.body
            except Exception as exc:  # noqa: BLE001
                status, doc = 500, {"error": "%s: %s" % (type(exc).__name__, exc)}
            self._reply(status, doc)

        def do_GET(self):
            self._handle("GET")

        def do_POST(self):
            self._handle("POST")

    return Handler


def serve(repo, port=4318, session=None, claude=None, read_only=True, prepared_operation=None):
    """(server, bridge), bound to 127.0.0.1 only.  The caller runs `server.serve_forever()`."""
    bridge = Bridge(repo, session=session, claude=claude, read_only=read_only, prepared_operation=prepared_operation)
    server = ThreadingHTTPServer(("127.0.0.1", int(port)), make_handler(bridge))
    server.daemon_threads = True
    if bridge.prepared:
        bridge.claude.prepared_bridge_url = "http://127.0.0.1:%d" % server.server_address[1]
    return server, bridge


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default=str(REPO_ROOT), help="the coordinating checkout whose records are read")
    ap.add_argument("--port", type=int, default=4318)
    ap.add_argument("--session", help="this bridge's session id (the id a hand-over declaration names); default: a new one")
    ap.add_argument("--read-only", action="store_true", help="explicitly select the default read-only mode; a prepared descriptor can permit its one bound operation")
    ap.add_argument("--prepared-operation", help="one immutable descriptor; enable only its bound operation through the restricted service route")
    a = ap.parse_args(argv)
    server, bridge = serve(a.repo, a.port, a.session, read_only=True, prepared_operation=a.prepared_operation)
    print(json.dumps({"listening": "http://127.0.0.1:%d" % server.server_address[1], **bridge.health()}), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
