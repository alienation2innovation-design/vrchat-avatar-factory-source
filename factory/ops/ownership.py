"""Who holds WRITABLE Lead ownership, derived from records that already exist.  There is one coordinating Lead; an interface (the terminal session, Studio) acts for it or is read-only.

    the coordinating checkout   chronicle/COORDINATING_CHECKOUT.json {checkout, reason, declared, declared_by}: the declaration factory.chronicle.writer already requires before a linked
                                worktree may record.  An interface other than the terminal holds ownership only when that SAME record says so: {"interface": "studio",
                                "interface_session": "<the bridge session id>", "handed_over_by", "handed_over_utc"}.  Absent `interface` = the terminal session holds it.
    the open plan               the product's open authority-bound plan (factory.avatar.active_mission.derive): no open plan, no writable work for anybody.
    the ownership epoch         tools.af.mission.claim_owner / fence (builds/_missions/<product>/owner.json): a holder claims the epoch and passes it as `owner_epoch` on every state-changing
                                operation; whoever claims after it revokes it, and the fence refuses the replaced holder.

`lead_ownership` reads, `claim_epoch` calls the mission's own claim.

HANDOVER (2026-11-06).  Moving writable ownership between interfaces changes TWO records (the declaration and each mission's epoch), and a launch decides in one place and starts
its writer in another.  Three things make that safe, all on the mission's own owner lock (tools.af.mission.owner_lock):

    the launch step        `register_launch`: inside the owner lock, the final authority check (no transfer pending, the declaration names the ACTING interface, the epoch is current)
                           and a durable launch registration builds/_missions/<product>/launches/<operation id>.json {pid, creation time, epoch, receipt path} happen as ONE step.  The
                           writer then starts outside the lock.  The registration ends only with a recorded outcome (the executor receipt's final state, or a refusal that wrote nothing).
                           It is a launch lock keyed by the identity the receipt already carries, not a ledger: what a job DID is still read from the executor's records.
    the handover           `hand_over`: inside the owner locks of every product, refuses while any launch is unresolved (registered and not yet at its receipt, waiting for the queue,
                           running, finished-but-unrecorded, or of UNCERTAIN outcome), while Studio holds an accepted request with no outcome, or while Blender / Unity / a storage
                           reservation is live.  Then: transfer-pending record -> epoch bump -> declaration replace -> receipt -> pending record removed.
    the pending record     tools.af.mission.transfer_pending: while it exists the mission fence raises, claim_owner claims nothing, the watchdog restarts nothing, `start` refuses and
                           `lead_ownership.may_mutate` is false for BOTH holders.  A handover interrupted after any write therefore leaves nobody able to launch; only `recover`
                           (explicit, recorded, with a further epoch bump) clears it.  Nothing recovers by itself."""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import os
import time
from pathlib import Path

TERMINAL = "terminal"
STUDIO = "studio"
INTERFACES = (TERMINAL, STUDIO)
_ACTING = contextvars.ContextVar("af_acting_interface", default=(TERMINAL, None))


@contextlib.contextmanager
def acting_as(interface, session):
    """The interface this call acts for.  The Studio bridge wraps its dispatches in acting_as("studio", <its session>); everything else (the CLI, the MCP server, a terminal session) is the terminal.
    It is set by the service, never read from a caller's arguments."""
    token = _ACTING.set((interface, session))
    try:
        yield
    finally:
        _ACTING.reset(token)


def acting():
    return _ACTING.get()


def _jload(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _same(a, b):
    try:
        return Path(str(a)).resolve() == Path(str(b)).resolve()
    except OSError:
        return False


def lead_ownership(repo, product=None, *, interface="studio", session=None, plan=True, derive=None):
    """{coordinating_checkout, this_checkout_is_coordinating, holder{interface, session, declared_by, declared}, plan, epoch, may_mutate, why[]} for `interface`/`session` asking about `repo`.
    `may_mutate` is true only when the declaration names this checkout AND this interface AND this session, and (when `plan`) the product's active mission is CURRENT with an open plan."""
    from factory.chronicle.writer import COORDINATING_MARKER
    repo = Path(repo)
    rec = _jload(repo / COORDINATING_MARKER)
    out = {"coordinating_checkout": (rec or {}).get("checkout"), "this_checkout_is_coordinating": bool(rec) and _same(rec.get("checkout"), repo),
           "holder": {"interface": (rec or {}).get("interface") or TERMINAL, "session": (rec or {}).get("interface_session"), "declared_by": (rec or {}).get("handed_over_by") or (rec or {}).get("declared_by"),
                      "declared": (rec or {}).get("handed_over_utc") or (rec or {}).get("declared")},
           "asking": {"interface": interface, "session": session}, "plan": None, "epoch": None, "may_mutate": False, "why": []}
    if rec is None:
        out["why"].append("no chronicle/COORDINATING_CHECKOUT.json in %s: no checkout is declared the coordinating one" % repo)
    elif not out["this_checkout_is_coordinating"]:
        out["why"].append("the coordinating checkout is %s, not %s" % (rec.get("checkout"), repo))
    from tools.af import mission as MI
    out["transfer"] = MI.transfer_pending(repo)
    if out["transfer"]:
        out["why"].append("%s: neither holder may change anything until it is recovered explicitly (python -m tools.af.ops handover --recover forward|back)" % MI._transfer_words(out["transfer"]))
    if out["holder"]["interface"] != interface:
        out["why"].append("writable Lead ownership is held by the %s session (%s); %s is read-only plus requests until an explicit hand-over is recorded in the coordinating declaration"
                          % (out["holder"]["interface"], out["holder"]["declared_by"] or "undeclared", interface))
    elif not session or out["holder"]["session"] != session:
        out["why"].append("the declaration names %s session %s, not this one (%s)" % (interface, out["holder"]["session"], session))
    if product:
        owner = _jload(_mission_dir(repo, product) / "owner.json")
        out["epoch"] = (owner or {}).get("epoch")
        if plan:
            try:
                from factory.avatar import active_mission as AM
                m = (derive or AM.derive)(repo, product=product) or {}
                out["plan"] = {"id": (m.get("plan") or {}).get("id"), "status": m.get("status"), "candidate_sha256": (m.get("candidate") or {}).get("sha256")}
                cache = m.get("cache") if isinstance(m.get("cache"), dict) else None
                if cache:                                              # a status read through the bridge: say whether this is a reused derivation, and never let an unverified one read as permission (audit 2026-11-12 O6)
                    out["plan"]["cache"] = cache
                    if not cache.get("verified"):
                        out["why"].append("the active mission of %s was derived while its inputs could not be verified (%s): this status read grants nothing; a state-changing call derives afresh"
                                          % (product, cache.get("why") or "no detail"))
                if not out["plan"]["id"]:
                    out["why"].append("no open authority-bound plan exists for %s" % product)
                if m.get("status") != "CURRENT":                       # a plan id is not authority: only a mission that holds against live state is writable (audit 2026-11-12 O2)
                    out["plan"]["problems"] = [str(x) for x in (m.get("problems") or [])][:8]
                    out["why"].append("the active mission of %s is %s, not CURRENT%s" % (product, m.get("status"), (": " + "; ".join(out["plan"]["problems"])) if out["plan"]["problems"] else ""))
            except Exception as exc:  # noqa: BLE001 - an underivable mission is a reason, never a pass
                out["why"].append("the active mission of %s could not be derived: %s" % (product, str(exc)[:160]))
    out["may_mutate"] = not out["why"]
    return out


def _mission_dir(repo, product):
    from factory.supervisor.lease import builds_root
    return builds_root(repo) / "_missions" / product


def claim_epoch(repo, product, stale_s=60.0, *, interface=None, session=None):
    """The mission's own ownership claim (tools.af.mission.claim_owner): returns the epoch to pass as `owner_epoch`, or None when a live owner holds it, a transfer is
    pending, or the claiming interface is not the declared holder.  `interface`/`session` name the claimer (the Studio bridge passes its own); default: the acting one."""
    from tools.af import mission as MI
    if interface is None:
        return MI.claim_owner(repo, product, stale_s)
    with acting_as(interface, session):
        return MI.claim_owner(repo, product, stale_s)


# --------------------------------------------------------------------------- the launch step
def _declaration(repo):
    from factory.chronicle.writer import COORDINATING_MARKER
    return Path(repo) / COORDINATING_MARKER


def holder_problem(repo):
    """None, or why the ACTING interface is not the declared holder of writable ownership.  No declaration at all = the terminal holds it (the state before any hand-over existed)."""
    interface, session = _ACTING.get()
    path = _declaration(repo)
    rec = _jload(path)
    if rec is None:
        if path.exists():
            return "the coordinating declaration %s cannot be read: nobody is established as the holder" % path
        return None if interface == TERMINAL else "no coordinating declaration exists: the %s interface holds nothing" % interface
    held = rec.get("interface") or TERMINAL
    if held != interface:
        return "writable Lead ownership is held by the %s interface (session %s); the %s interface may not launch, adopt or record until an explicit handover" % (held, rec.get("interface_session"), interface)
    if interface != TERMINAL and rec.get("interface_session") != session:
        return "the declaration names %s session %s, not this one (%s)" % (interface, rec.get("interface_session"), session)
    return None


def authority_problem(repo, product, epoch):
    """(category, detail) or None.  Called INSIDE the product's owner lock: an interrupted transfer, a declaration that names another holder, or a superseded epoch."""
    from tools.af import mission as MI
    t = MI.transfer_pending(repo)
    if t:
        return ("POLICY_REFUSED", "%s: nobody may launch, adopt or record until it is recovered explicitly (python -m tools.af.ops handover --recover forward|back)" % MI._transfer_words(t))
    why = holder_problem(repo)
    if why:
        return ("POLICY_REFUSED", why)
    if epoch is not None:
        cur = (MI.jread(MI.mdir(repo, product) / "owner.json") or {}).get("epoch", -1)
        if int(cur) != int(epoch):
            return ("WORKER_LOST", "this owner was replaced (epoch %s superseded by %s): it may no longer dispatch or adopt work for %s" % (epoch, cur, product))
    return None


def under_authority(repo, product, epoch, action=lambda: None):
    """Run `action` inside the owner lock after the authority check.  Returns None, or (category, detail) and `action` did not run."""
    from tools.af import mission as MI
    with MI.owner_lock(repo, product):
        why = authority_problem(repo, product, epoch)
        if why:
            return why
        action()
    return None


def launch_dir(repo, product):
    return _mission_dir(repo, product) / "launches"


def _resolution_path(repo, ident):
    from factory.supervisor.lease import builds_root
    return builds_root(repo) / "_missions" / "_launch-resolutions" / ("%s.json" % ident)


def register_launch(repo, product, operation_id, *, epoch=None, receipt=None, label=None):
    """The launch step: authority check + durable registration, as one step inside the owner lock.  None, or (category, detail) and nothing was registered.
    A live registration of the same operation by ANOTHER process is that operation already being dispatched: LEASE_HELD, and nothing is started twice."""
    from tools.af import mission as MI
    with MI.owner_lock(repo, product):
        why = authority_problem(repo, product, epoch)
        if why:
            return why
        # A resolution and a launch registration are mutually exclusive, and both are decided inside owner locks: resolve_request / resolve_launch hold this product's
        # lock while they look for a registration and write the resolution; this step holds it while it looks for a resolution and writes the registration.  Whichever
        # commits first wins, and an operation that was explicitly resolved is NEVER dispatched afterwards (a queued dispatch included): another attempt is a new job.
        res = resolved_operation(repo, operation_id)
        if res is not None:
            return ("POLICY_REFUSED", "operation %s was explicitly resolved as not launched by %s at %s (%s): it is never dispatched; another attempt is a new prepared operation"
                    % (operation_id, res.get("by"), res.get("at_utc"), res.get("request_id") or "launch"))
        path = launch_dir(repo, product) / ("%s.json" % operation_id)
        cur = MI.jread(path)
        if isinstance(cur, dict) and cur.get("pid") != os.getpid() and MI.alive(cur):
            return ("LEASE_HELD", "operation %s is already being dispatched by pid %s (registered %s); nothing is started twice" % (operation_id, cur.get("pid"), cur.get("registered_utc")))
        interface, session = _ACTING.get()
        MI.jwrite(path, {"schema": "af-launch-registration/1", "operation_id": operation_id, "product": product, "epoch": epoch, "interface": interface, "session": session,
                         "receipt": str(receipt).replace(chr(92), "/") if receipt else None, "label": label, "registered_utc": MI.now(), **MI.ident(os.getpid())})
    return None


def resolved_operation(repo, operation_id):
    """The explicit resolution that names this operation id (a Studio request resolved as never launched, or a launch of uncertain outcome that was disposed of), else None.
    Read from the durable records, so it holds across a bridge restart."""
    from factory.supervisor.lease import builds_root
    d = builds_root(repo) / "_missions" / "_launch-resolutions"
    if not operation_id or not d.is_dir():
        return None
    for f in sorted(d.glob("*.json")):
        doc = _jload(f)
        if isinstance(doc, dict) and doc.get("operation_id") == operation_id:
            return doc
    return None


def registered_by_this_process(repo, product, operation_id):
    """True when THIS process holds the launch registration of the operation (the operations layer took the launch step before calling the executor)."""
    from tools.af import mission as MI
    cur = MI.jread(launch_dir(repo, product) / ("%s.json" % operation_id))
    return isinstance(cur, dict) and cur.get("pid") == os.getpid() and MI.alive(cur)


def settle_launch(repo, product, operation_id, receipt=None):
    """End a launch registration when its outcome is RECORDED: the receipt holds a final state, or no receipt exists because the executor refused before writing anything.
    A registration whose receipt still says PREPARED stays: the job is in flight or its outcome is uncertain."""
    path = launch_dir(repo, product) / ("%s.json" % operation_id)
    if receipt is not None and Path(receipt).is_file():
        doc = _jload(receipt)
        if not isinstance(doc, dict) or doc.get("state") == "PREPARED":
            return False
    with contextlib.suppress(OSError):
        path.unlink()
    return True


IN_FLIGHT, UNCERTAIN, RESOLVED = "IN_FLIGHT", "UNCERTAIN", "RESOLVED"


def _state_sha(reg_path, receipt):
    h = hashlib.sha256()
    for p in (reg_path, receipt):
        try:
            h.update(Path(p).read_bytes() if p else b"-")
        except OSError:
            h.update(b"-")
    return h.hexdigest()


def launch_state(repo, reg_path):
    """{operation_id, product, state, why, adoptable} of one launch registration, DERIVED each time from the registration, its dispatcher process and the executor's receipt."""
    from factory.avatar import finish as FIN
    from tools.af import mission as MI
    reg_path = Path(reg_path)
    reg = MI.jread(reg_path)
    name = reg_path.name[:-5]
    if not isinstance(reg, dict):
        return {"operation_id": name, "product": None, "state": UNCERTAIN, "why": "its launch registration cannot be read", "adoptable": False}
    out = {"operation_id": reg.get("operation_id") or name, "product": reg.get("product"), "adoptable": False}
    receipt = reg.get("receipt")
    res = _jload(_resolution_path(repo, out["operation_id"]))
    if isinstance(res, dict) and res.get("state_sha256") == _state_sha(reg_path, receipt):
        return {**out, "state": RESOLVED, "why": "explicitly resolved by %s: %s" % (res.get("by"), res.get("reason"))}
    dispatcher = MI.alive(reg)
    if receipt and Path(receipt).is_file() and str(reg.get("label") or "").startswith("controller:"):
        from tools.phase import controller_repair as CR
        try:
            st = CR.reconcile(repo, receipt)
        except (OSError, ValueError) as exc:
            return {**out, "state": UNCERTAIN, "why": "its executor receipt cannot be read (%s)" % exc}
        if st.get("recorded"):
            return {**out, "state": RESOLVED, "why": "its receipt records %s" % st.get("state")}
        if st["state"] in ("RUNNING", "UNKNOWN"):
            return {**out, "state": IN_FLIGHT, "why": "%s: %s" % (st["state"], st.get("waiting_on"))}
        if dispatcher:
            return {**out, "state": IN_FLIGHT, "why": "its dispatcher (pid %s) is alive; last stage logged: %s" % (reg.get("pid"), st.get("last_stage"))}
        return {**out, "state": UNCERTAIN, "why": "INTERRUPTED: the dispatcher is gone, no Editor of this job is running and the receipt says PREPARED (last stage logged: %s); it needs an explicit disposition and is never resumed" % st.get("last_stage")}
    if receipt and Path(receipt).is_file():
        try:
            st = FIN.reconcile_repair(repo, receipt)
        except (OSError, ValueError) as exc:
            return {**out, "state": UNCERTAIN, "why": "its executor receipt cannot be read (%s)" % exc}
        if st.get("recorded"):
            return {**out, "state": RESOLVED, "why": "its receipt records %s" % st.get("state")}
        s = st["state"]
        if s in ("RUNNING", "STARTING", "QUEUED", "FINISHING", "RECONCILING"):
            return {**out, "state": IN_FLIGHT, "why": "%s%s" % (s, (": " + st["waiting_on"]) if st.get("waiting_on") else "")}
        if s in ("COMPLETED_UNRECORDED", "REJECTED_UNRECORDED"):
            return {**out, "state": UNCERTAIN, "adoptable": True, "why": "%s: its writer finished and the result is not recorded; adopt it with job-resume before ownership moves" % s}
        if dispatcher:
            return {**out, "state": IN_FLIGHT, "why": "its dispatcher (pid %s) is alive and waiting for resources" % reg.get("pid")}
        return {**out, "state": UNCERTAIN, "why": "%s: not running and incomplete (%s); it needs an explicit disposition" % (s, "; ".join(st.get("missing") or []) or "no detail")}
    if dispatcher:
        return {**out, "state": IN_FLIGHT, "why": "accepted past the launch step; its dispatcher (pid %s) has not yet written the executor receipt" % reg.get("pid")}
    return {**out, "state": UNCERTAIN, "why": "registered at the launch step, its dispatcher is gone and no executor receipt exists: no record establishes whether a writer was started"}


def launches(repo, products):
    out = []
    for product in products:
        d = launch_dir(repo, product)
        if d.is_dir():
            out += [{**launch_state(repo, f), "registration": str(f)} for f in sorted(d.glob("*.json"))]
    return out


def resolve_launch(repo, product, operation_id, *, by, reason):
    """Explicitly dispose of a launch of UNCERTAIN outcome so that it stops blocking a handover.  Refused for a launch in flight, for one whose finished result can be adopted
    (job-resume records it), and while a Blender job with its label is registered.  Launches nothing and records the disposition (the mission ledger and one resolution record
    bound to the exact registration and receipt bytes: a later change reopens it)."""
    from factory.avatar import blender_lock as BL
    from tools.af import mission as MI
    if not by or not reason:
        return {"state": "REFUSED", "why": ["a resolution names who decided it and why"]}
    with MI.owner_lock(repo, product):
        path = launch_dir(repo, product) / ("%s.json" % operation_id)
        if not path.is_file():
            return {"state": "REFUSED", "why": ["no launch registration %s exists for %s" % (operation_id, product)]}
        st = launch_state(repo, path)
        if st["state"] == RESOLVED:
            return {"state": "RESOLVED", "already": True, "why": [st["why"]]}
        if st["state"] != UNCERTAIN or st.get("adoptable"):
            return {"state": "REFUSED", "why": ["%s is %s (%s): %s" % (operation_id, st["state"], st["why"], "adopt its result with job-resume" if st.get("adoptable") else "it is still in flight")]}
        reg = MI.jread(path) or {}
        mine = [h for h in BL.holders(repo) if reg.get("label") and h.get("label") == reg.get("label")]
        if mine:
            return {"state": "REFUSED", "why": ["a Blender job labelled %s is registered (pid %s): the launch is running" % (reg.get("label"), mine[0].get("blender_pid"))]}
        if str(reg.get("label") or "").startswith("controller:") and reg.get("receipt") and Path(reg["receipt"]).is_file():
            from tools.phase import controller_repair as CR
            now = CR.reconcile(repo, reg["receipt"])                        # read again INSIDE the lock, at this moment: a dead bridge never resolves a job whose Editor still runs
            if now["state"] in ("RUNNING", "UNKNOWN"):
                return {"state": "REFUSED", "why": ["%s: %s" % (now["state"], now.get("waiting_on"))]}
        rec = {"schema": "af-launch-resolution/1", "operation_id": operation_id, "product": product, "was": st["why"], "by": by, "reason": reason, "at_utc": MI.now(),
               "state_sha256": _state_sha(path, reg.get("receipt"))}
        MI.jwrite(_resolution_path(repo, operation_id), rec)
        MI.ledger_append(repo, product, "launch_resolved", operation_id=operation_id, by=by, reason=reason, was=st["why"])
    return {"state": "RESOLVED", "record": str(_resolution_path(repo, operation_id)), "why": [st["why"]]}


# --------------------------------------------------------------------------- the handover
def _products(repo, extra=()):
    from factory.supervisor.lease import builds_root
    names = set(extra or ())
    for base in (Path(repo) / "avatar-projects", builds_root(repo) / "_missions"):
        if base.is_dir():
            names |= {p.name for p in base.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))}
    return sorted(names)


def handover_blockers(repo, products, *, host=True):
    """What must end, be adopted or be explicitly resolved before ownership may move.  [] = nothing is in flight."""
    from factory import storage as ST
    from factory.supervisor.lease import builds_root
    from tools.af import mission as MI
    out = []
    for st in launches(repo, products):
        if st["state"] != RESOLVED:
            out.append("launch %s (%s) is %s: %s" % (st["operation_id"], st["product"], st["state"], st["why"]))
    known = {st["operation_id"] for st in launches(repo, products)}
    req = builds_root(repo) / "_studio" / "requests"
    if req.is_dir():
        for f in sorted(req.glob("*.request.json")):
            doc = _jload(f)
            rec = (doc or {}).get("request") if isinstance(doc, dict) else None
            if not isinstance(doc, dict) or doc.get("state") != "DONE":
                rid = (rec or {}).get("request_id") or f.name[:-len(".request.json")]
                if (rec or {}).get("operation_id") in known:
                    continue                                              # its launch registration above already speaks for it
                res = _jload(_resolution_path(repo, rid))
                if isinstance(res, dict) and res.get("state_sha256") == _state_sha(f, None):
                    continue
                out.append("Studio request %s was accepted and has no recorded outcome (%s): UNCERTAIN until its executor records are reconciled or it is explicitly resolved "
                           "(python -m tools.af.ops handover --resolve-request %s --by ... --reason ...)" % (rid, f, rid))
    if host:
        out += ["%s: %s" % (k, v) for k, v in sorted(MI.host_locks(repo).items())]
        try:
            for r in ST.reservations(repo)["live"]:
                if r.get("kind") == "lifecycle":
                    # a job BETWEEN phases (its writer ended, its Unity verification has not started) keeps its space but runs nothing: that does not block a handover
                    running = [h for h in r.get("holders") or [] if ST._alive(h.get("pid"), h.get("pid_started"))]
                    out += ["a running phase of job %s holds its storage reservation: %s (pid %s)" % (r.get("key"), h.get("phase"), h.get("pid")) for h in running]
                else:
                    out.append("a live storage reservation: %s (pid %s, %s GB)" % (r.get("owner"), r.get("pid"), r.get("need_gb")))
        except Exception as exc:  # noqa: BLE001 - unreadable reservations are not 'no reservations'
            out.append("storage reservations cannot be read (%s)" % exc)
    return out


def _bump(repo, products, note):
    """Move every mission epoch on, owned by nobody: whoever held an epoch before is fenced, and the new holder claims a fresh one."""
    from tools.af import mission as MI
    after = {}
    for product in products:
        f = MI.mdir(repo, product) / "owner.json"
        cur = MI.jread(f)
        if cur is None and not f.exists():
            continue                                                      # no epoch was ever claimed for this product: nothing to revoke
        epoch = int((cur or {}).get("epoch", 0)) + 1
        MI.jwrite(f, {"epoch": epoch, "pid": None, "proc_start": None, "heartbeat_epoch": 0, "heartbeat_utc": MI.now(), "handover": note})
        MI.ledger_append(repo, product, "owner_handover", epoch=epoch, replaced=({"pid": (cur or {}).get("pid"), "epoch": (cur or {}).get("epoch")}), **note)
        after[product] = epoch
    return after


def _write_declaration(repo, rec, to, frm, by, reason, when):
    doc = dict(rec)
    doc.update({"interface": to["interface"], "interface_session": to["session"], "handed_over_by": by, "handed_over_utc": when, "handover_reason": reason,
                "previous_%s_session" % frm["interface"]: frm["session"]})
    path = _declaration(repo)
    tmp = path.with_suffix(path.suffix + ".tmp.%d" % os.getpid())
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + chr(10), encoding="utf-8", newline=chr(10))
    os.replace(tmp, path)
    return doc


def _write_receipt(repo, kind, doc):
    from factory.supervisor.lease import builds_root
    d = builds_root(repo) / "_studio" / "claude"
    d.mkdir(parents=True, exist_ok=True)
    path = d / ("ownership-%s-%s-%d.json" % (kind, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()), time.time_ns() % 1000000))
    path.write_text(json.dumps(doc, indent=1, sort_keys=True) + chr(10), encoding="utf-8", newline=chr(10))
    return str(path)


def resolve_request(repo, request_id, *, by, reason):
    """Explicitly dispose of a Studio request that was ACCEPTED and never reached the launch step (no launch registration, no executor receipt): the bridge stopped
    between its acceptance record and the operation.  Nothing is inferred about it and it is never resubmitted: this records, once, that a named person or Lead
    looked and that no executor record exists, so it stops blocking a handover.  Refused while a launch registration or an executor receipt exists for its operation
    (those are reconciled by job-status / job-resume / handover --resolve) and for a request that already has a recorded outcome.  The acceptance record itself is
    not edited; the same descriptor still never dispatches again."""
    from factory.ops import jobs as J
    from factory.supervisor.lease import builds_root
    from tools.af import mission as MI
    if not by or not reason:
        return {"state": "REFUSED", "why": ["a resolution names who decided it and why"]}
    path = builds_root(repo) / "_studio" / "requests" / ("%s.request.json" % request_id)
    if not path.is_file():
        return {"state": "REFUSED", "why": ["no accepted Studio request %s exists (%s)" % (request_id, path)]}
    doc = _jload(path)
    rec = (doc or {}).get("request") if isinstance(doc, dict) else None
    if isinstance(doc, dict) and doc.get("state") == "DONE":
        return {"state": "REFUSED", "why": ["request %s already has a recorded outcome; there is nothing to resolve" % request_id]}
    op_id = (rec or {}).get("operation_id")
    products = _products(repo)
    with contextlib.ExitStack() as stack:
        for product in products:
            stack.enter_context(MI.owner_lock(repo, product))
        registered = [st for st in launches(repo, products) if op_id and st["operation_id"] == op_id]
        if registered:
            return {"state": "REFUSED", "why": ["operation %s of this request has a launch registration (%s: %s): resolve that launch, not the request" % (op_id, registered[0]["state"], registered[0]["why"])]}
        receipts = [str(p) for p, _d in J.find_repairs(repo, op_id)] if op_id else []
        if receipts:
            return {"state": "REFUSED", "why": ["operation %s of this request has an executor receipt (%s): its outcome is read with job-status and completed with job-resume, never waved through" % (op_id, receipts[0])]}
        prior = _jload(_resolution_path(repo, request_id))
        if isinstance(prior, dict) and prior.get("state_sha256") == _state_sha(path, None):
            return {"state": "RESOLVED", "already": True, "record": str(_resolution_path(repo, request_id)), "why": ["explicitly resolved by %s: %s" % (prior.get("by"), prior.get("reason"))]}
        res = {"schema": "af-launch-resolution/1", "kind": "studio-request", "request_id": request_id, "operation_id": op_id, "disposition": "NOT_LAUNCHED_ABANDONED",
               "was": "accepted by Studio; no launch registration and no executor receipt exists for it", "by": by, "reason": reason, "at_utc": MI.now(), "state_sha256": _state_sha(path, None)}
        MI.jwrite(_resolution_path(repo, request_id), res)
    return {"state": "RESOLVED", "record": str(_resolution_path(repo, request_id)), "why": [res["was"]]}


def request_resolution(repo, request_id):
    """The explicit resolution of an accepted Studio request, when one is recorded and still bound to the acceptance record's exact bytes; else None."""
    from factory.supervisor.lease import builds_root
    path = builds_root(repo) / "_studio" / "requests" / ("%s.request.json" % request_id)
    res = _jload(_resolution_path(repo, request_id))
    return res if isinstance(res, dict) and res.get("kind") == "studio-request" and res.get("state_sha256") == _state_sha(path, None) else None


def hand_over(repo, *, to_interface, to_session, by, reason, products=None, _fault=None, lock_timeout=30.0):
    """Move writable Lead ownership to `to_interface`/`to_session`.  {state: TRANSFERRED | REFUSED, why[], from, to, epochs, receipt}.
    Refused while anything is in flight (see handover_blockers) or a transfer is pending.  `_fault(step)` is the test hook that stands for the process dying after a write."""
    from tools.af import mission as MI
    repo = Path(repo)
    fault = _fault or (lambda step: None)
    if to_interface not in INTERFACES or not to_session or not by or not reason:
        return {"state": "REFUSED", "why": ["a handover names the receiving interface (%s), its session, who hands over and why" % " | ".join(INTERFACES)]}
    products = _products(repo, products)
    to = {"interface": to_interface, "session": to_session}
    with contextlib.ExitStack() as stack:
        for product in products:
            try:
                stack.enter_context(MI.owner_lock(repo, product, lock_timeout))
            except TimeoutError:
                # somebody is inside the owner lock of this product right now: a launch step, an adoption or a result being recorded.  Ownership does not move under it.
                return {"state": "REFUSED", "why": ["the owner lock of %s is held: a launch, an adoption or a result is being recorded right now; nothing was changed, try again when it ends" % product]}
        t = MI.transfer_pending(repo)
        if t:
            return {"state": "REFUSED", "why": ["%s: recover it first (handover --recover forward|back); a second handover never papers over an interrupted one" % MI._transfer_words(t)]}
        rec = _jload(_declaration(repo))
        if not isinstance(rec, dict):
            return {"state": "REFUSED", "why": ["no readable coordinating declaration %s: there is no ownership to hand over" % _declaration(repo)]}
        if not _same(rec.get("checkout"), repo):
            return {"state": "REFUSED", "why": ["the coordinating checkout is %s, not %s" % (rec.get("checkout"), repo)]}
        frm = {"interface": rec.get("interface") or TERMINAL, "session": rec.get("interface_session")}
        if frm == to:
            return {"state": "REFUSED", "why": ["%s session %s already holds writable ownership" % (to_interface, to_session)], "from": frm, "to": to}
        blockers = handover_blockers(repo, products)
        if blockers:
            return {"state": "REFUSED", "why": blockers, "from": frm, "to": to}
        when = MI.now()
        before = {p: (MI.jread(MI.mdir(repo, p) / "owner.json") or {}).get("epoch") for p in products}
        pending = {"schema": "af-ownership-transfer/1", "from": frm, "to": to, "products": products, "epochs_before": before, "by": by, "reason": reason, "started_utc": when,
                   "declaration_before": rec, **MI.ident(os.getpid())}
        MI.jwrite(MI.transfer_path(repo), pending)
        fault("pending")
        after = _bump(repo, products, {"from": frm, "to": to, "by": by})
        fault("epochs")
        _write_declaration(repo, rec, to, frm, by, reason, when)
        fault("declaration")
        receipt = _write_receipt(repo, "handover", {"schema": "af-ownership-handover/1", "from": frm, "to": to, "by": by, "reason": reason, "at_utc": when, "products": products,
                                                    "epochs_before": before, "epochs_after": after, "in_flight_at_handover": []})
        fault("receipt")
        MI.transfer_path(repo).unlink()
    return {"state": "TRANSFERRED", "from": frm, "to": to, "epochs": after, "receipt": receipt, "why": []}


def recover(repo, direction, *, by, reason, interface=None, session=None):
    """Finish (`forward`) or undo (`back`) an INTERRUPTED handover, explicitly.  Every mission epoch is bumped again (so an epoch from either side of the interruption is fenced),
    the declaration is written for the chosen holder, a receipt is written and the pending record is removed.  When the pending record cannot be read the holder must be named."""
    from tools.af import mission as MI
    repo = Path(repo)
    if direction not in ("forward", "back") or not by or not reason:
        return {"state": "REFUSED", "why": ["recovery names a direction (forward | back), who decides and why"]}
    t = MI.transfer_pending(repo)
    if not t:
        return {"state": "REFUSED", "why": ["no ownership transfer is pending: there is nothing to recover"]}
    products = _products(repo, t.get("products") or ())
    with contextlib.ExitStack() as stack:
        for product in products:
            stack.enter_context(MI.owner_lock(repo, product))
        t = MI.transfer_pending(repo)
        if not t:
            return {"state": "REFUSED", "why": ["no ownership transfer is pending: there is nothing to recover"]}
        target = {"interface": interface, "session": session} if interface else (None if t.get("unreadable") else t.get("to" if direction == "forward" else "from"))
        if not target or target.get("interface") not in INTERFACES or (target["interface"] != TERMINAL and not target.get("session")):
            return {"state": "REFUSED", "why": ["the pending transfer record cannot be read, so the holder is not known: name it (--to terminal|studio --session <id>)" if t.get("unreadable")
                                                else "the pending transfer names no usable %s holder: name it (--to, --session)" % direction]}
        blockers = handover_blockers(repo, products, host=False)
        if blockers:
            return {"state": "REFUSED", "why": blockers}
        rec = _jload(_declaration(repo))
        base = rec if isinstance(rec, dict) else t.get("declaration_before")
        if not isinstance(base, dict):
            return {"state": "REFUSED", "why": ["neither the declaration nor the pending record holds a readable declaration to restore"]}
        when = MI.now()
        other = (t.get("from") if direction == "forward" else t.get("to")) or {"interface": STUDIO if target["interface"] == TERMINAL else TERMINAL, "session": None}
        after = _bump(repo, products, {"recovered": direction, "to": target, "by": by})
        if direction == "back" and isinstance(t.get("declaration_before"), dict) and not interface:
            path = _declaration(repo)
            tmp = path.with_suffix(path.suffix + ".tmp.%d" % os.getpid())
            tmp.write_text(json.dumps(t["declaration_before"], indent=2, ensure_ascii=False) + chr(10), encoding="utf-8", newline=chr(10))
            os.replace(tmp, path)
        else:
            _write_declaration(repo, base, target, other, by, reason, when)
        receipt = _write_receipt(repo, "recovery", {"schema": "af-ownership-recovery/1", "direction": direction, "holder": target, "by": by, "reason": reason, "at_utc": when,
                                                    "interrupted": {k: v for k, v in t.items() if k != "declaration_before"}, "epochs_after": after})
        for product in after:
            MI.ledger_append(repo, product, "owner_handover_recovered", direction=direction, holder=target, by=by)
        MI.transfer_path(repo).unlink()
    return {"state": "RECOVERED", "direction": direction, "holder": target, "epochs": after, "receipt": receipt, "why": []}
