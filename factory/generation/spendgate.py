"""The gated path for PAID provider calls (Gary: avatar spend is pre-authorised; this is how it stays bounded).

netguard refuses live provider egress from an assistant session or a worktrees/ path.  The ONE exception is a `PaidRun`: a context manager that exists only when all of these hold --

  1. the running script is registered as class `paid_generation` for that provider in contracts/pipeline/writer-gate.json (an unregistered or differently-classed script is refused);
  2. a Chronicle `run_started` event is appended and READ BACK, with the decisions block carrying lord-z seq 47 and 55 (tools/phase/writer_gate._run_started; no event, no run);
  3. contracts/spend.json names the provider, its hosts, a per-run cap and a per-call maximum;

and every PAID call (an HTTP POST of phase SUBMIT) is individually `authorise`d first: the caller's ledger slot is written BEFORE this, the per-call credits are checked against the per-call maximum and the
running total against the per-run cap, and a Chronicle event naming the slot is appended and read back; the transport's SUBMIT path then CONSUMES that one authorisation (`consume_paid_authorisation`), so an
unauthorised POST, a second POST on one authorisation, or a POST outside a PaidRun is refused before any socket opens.  Free calls (preflight, retrieve, download) are allowed for the run's hosts only.  The
pytest refusal and the provider's host allow-list are never lifted.
"""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
_LOCK = threading.Lock()
_ACTIVE: list = []


class SpendRefused(RuntimeError):
    pass


def load_policy(repo_root=None) -> dict:
    p = Path(repo_root or REPO) / "contracts" / "spend.json"
    if not p.is_file():
        raise SpendRefused("contracts/spend.json is missing: no spend policy, no paid run")
    return json.loads(p.read_text(encoding="utf-8"))


def _main_script(main_script=None):
    if main_script is not None:
        return str(main_script)
    m = sys.modules.get("__main__")
    return str(getattr(m, "__file__", "") or "")


class PaidRun:
    def __init__(self, script: str, provider: str, *, repo_root=None, chronicle=None, authority_resolver=None, main_script=None, region="garments-lower"):
        self.script, self.provider = script, provider
        self.repo_root = Path(repo_root or REPO)
        self._chronicle, self._resolver, self._main, self.region = chronicle, authority_resolver, main_script, region
        self.run_id = None
        self.event_id = None
        self.authorised_total = 0
        self.slots: dict = {}
        self._armed = None
        self.policy = None

    def __enter__(self):
        from tools.phase import writer_gate as WG
        reg = WG.load_registry(self.repo_root)["scripts"].get(self.script)
        if not reg or reg.get("class") != "paid_generation" or self.provider not in (reg.get("providers") or []):
            raise SpendRefused("SPEND REFUSED: %s is not registered as a paid_generation script for provider %r in contracts/pipeline/writer-gate.json" % (self.script, self.provider))
        running = _main_script(self._main).replace("\\", "/")
        if not running.endswith(self.script):
            raise SpendRefused("SPEND REFUSED: the running script is %r, not the registered %s (a paid run may only be entered by the script it is registered to)" % (running, self.script))
        pol = load_policy(self.repo_root)["providers"].get(self.provider)
        if not pol:
            raise SpendRefused("SPEND REFUSED: contracts/spend.json has no policy for provider %r" % self.provider)
        self.policy = pol
        rr = WG._run_started(self.region, self.script, "paid:" + self.provider, self.repo_root, self._chronicle, self._resolver)
        self.run_id, self.event_id = rr["run_id"], rr["event"]["event_id"]
        with _LOCK:
            _ACTIVE.append(self)
        return self

    def __exit__(self, *exc):
        with _LOCK:
            if self in _ACTIVE:
                _ACTIVE.remove(self)
        return False

    def allows_host(self, host: str) -> bool:
        return str(host).strip().lower() in {h.lower() for h in self.policy["hosts"]}

    def _chron(self):
        from factory.chronicle.writer import Chronicle
        return self._chronicle or Chronicle(self.repo_root, "lord-z")

    def authorise(self, slot_id: str, credits: int):
        """Before ONE paid call: caps, then a Chronicle event read back.  The caller has already written its ledger slot."""
        if self._armed is not None:
            raise SpendRefused("SPEND REFUSED: slot %s is still authorised and unspent; one authorisation covers one paid call" % self._armed)
        per_call = int(self.policy["per_call_max_credits"])
        cap = int(self.policy["per_run_cap_credits"])
        if credits > per_call:
            raise SpendRefused("SPEND REFUSED: %d credits exceeds the per-call maximum %d (contracts/spend.json)" % (credits, per_call))
        if self.authorised_total + credits > cap:
            raise SpendRefused("SPEND REFUSED: %d + %d credits would exceed the per-run cap %d (contracts/spend.json)" % (self.authorised_total, credits, cap))
        c = self._chron()
        ev, _ = c.append("note", actor_type="supervisor", status="REPORTED", admitted_by="supervisor", logical_key="paid-call:%s:%s" % (self.run_id, slot_id),
                         headline="PAID CALL AUTHORISED (%s): slot %s, %d credits, run %s, running total %d of cap %d" % (self.provider, slot_id, credits, self.run_id, self.authorised_total + credits, cap),
                         run_id=self.run_id, slot_id=slot_id, credits=int(credits), provider=self.provider, evidence_path="contracts/spend.json")
        if not any(e.get("event_id") == ev["event_id"] for e in c.read()):
            raise SpendRefused("SPEND REFUSED: the paid-call event was appended but not read back")
        self.authorised_total += int(credits)
        self._armed = slot_id
        self.slots[slot_id] = {"credits": int(credits), "event_id": ev["event_id"]}

    def consume(self):
        if self._armed is None:
            raise SpendRefused("SPEND REFUSED: a paid call (POST) without an authorisation: call PaidRun.authorise(slot) after the ledger write, before the submit")
        slot, self._armed = self._armed, None
        return slot

    def outcome(self, slot_id: str, *, task_id=None, consumed_credits=None, state=""):
        c = self._chron()
        c.append("note", actor_type="supervisor", status="REPORTED", admitted_by="supervisor", logical_key="paid-outcome:%s:%s" % (self.run_id, slot_id),
                 headline="PAID CALL OUTCOME (%s): slot %s task %s state %s vendor-reported credits %s" % (self.provider, slot_id, task_id, state, consumed_credits),
                 run_id=self.run_id, slot_id=slot_id, task_id=task_id, consumed_credits=consumed_credits, evidence_path="contracts/spend.json")


def active_for(host: str):
    with _LOCK:
        for r in reversed(_ACTIVE):
            if r.allows_host(host):
                return r
    return None


def consume_paid_authorisation(host: str):
    """Called by the transport on a live SUBMIT (POST): the active PaidRun must hold one unspent authorisation."""
    r = active_for(host)
    if r is None:
        raise SpendRefused("SPEND REFUSED: a paid call outside a PaidRun (no gated path, no authorisation)")
    return r.consume()
