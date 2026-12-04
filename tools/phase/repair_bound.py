"""Milestone 3 (gameplan 2026-10-24, amendment R6): the repair bound with SIMULTANEOUS final-state revalidation.

    "2 local repair attempts + 1 technically-authorized route reconsideration, then escalation with evidence; never paid-retry authority.  Every repair recheck is the simultaneous final-state validation -- anchors, envelope,
    openings, layer order, rigidity, and the cumulative-displacement gate together, on the bytes as they now stand."

A `RepairLedger` is bound to (product, component, intent sha256, lineage).  It never writes geometry: the caller passes plain callables (the repair, the revalidator, the zones of the displacement gate), so no writer is hard-coded here.

    led = RepairLedger("lord-z", "trousers-sash-panels", intent_sha, "lord-z-full-rebuild-v1", baseline=Candidate(V, F, "f4"), revalidate=standard_revalidator(intent, BV, BF, parts),
                       displacement_zones=lambda cand: {"fitted": mask}, displacement_cap_mm=8.0)
    r = led.attempt(RepairRequest("local", repair=lambda cand: Candidate(V2, cand.F), stage="fit", description="..."))
    r.status   ACCEPTED | REJECTED | INVALID_STALE | INFEASIBLE | ESCALATE | REFUSED

RULES (each is a tested negative fixture, tests/unit/pipeline/test_repair_bound.py)
  * The six constraints are measured TOGETHER on the candidate's FINAL bytes (its mesh sha256), after every candidate-changing repair.  A measurement carries the sha256 of the bytes it measured; one that does not name the bytes now in
    hand is STALE and is never used (record_not_live: a final-only mutation invalidates every earlier measurement).  A constraint nobody measured is UNMEASURED, and UNMEASURED never accepts.
  * ACCEPTED needs all six PASS (NOT_APPLICABLE is allowed only with the record-derived reason that the M2 checks attach, and never for all six).  Anything else is a REJECTED trial: kept SEPARATELY (`trials`), the last valid
    checkpoint stays what it was, and the next repair starts from the checkpoint (or the baseline when none is valid), never from a failed trial.
  * Budget: `local_repairs_max` (2) and `route_reconsiderations_max` (1) are read from the intent record (`qualification.repair_limits`) when given.  A request beyond the budget is refused and answered with ESCALATE and an evidence packet.
  * PAID retry authority is never granted (`paid_retry_authority` must stay false): a request that names a paid or generation route (paid flag, credits, a route/tag naming Meshy, generation, credits, spend) is REFUSED.  A route
    reconsideration needs a named technical authority and a basis free of unrun research tracks (R3).
  * An impossible requested fit is typed INFEASIBLE with the CONFLICTING constraints (`lipschitz_feasibility`), never relaxed: the ledger does not loosen a band to make a request succeed.
"""
from __future__ import annotations

import copy
import hashlib
import re
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

import numpy as np

from tools.phase import displacement as DISP
from tools.phase import intent_checks as IC

SCHEMA = "af-repair-escalation/1"
CONSTRAINTS = ("anchors", "envelope", "openings", "layer_order", "rigidity", "cumulative_displacement")
ACCEPTED, REJECTED, INVALID_STALE, INFEASIBLE, ESCALATE, REFUSED = "ACCEPTED", "REJECTED", "INVALID_STALE", "INFEASIBLE", "ESCALATE", "REFUSED"
STAGE_ORDER = ("registration", "retopology", "shaping", "fit", "repair", "bake")
DEFAULT_CONSTRAINT_STAGE = {"anchors": "registration", "envelope": "shaping", "openings": "retopology", "layer_order": "fit", "rigidity": "registration", "cumulative_displacement": "repair"}
_PAID = re.compile(r"(meshy|generat|credit|paid|purchase|spend|buy)", re.I)
_UNRUN = re.compile(r"PRX[-_ ]?[4-9]", re.I)


# ---- candidates and measurements --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Candidate:
    V: np.ndarray
    F: np.ndarray
    label: str = ""

    @property
    def sha256(self) -> str:
        return IC.mesh_sha256(self.V, self.F)


def validate_measurements(candidate_sha256: str, measurements: Mapping[str, Mapping] | None):
    """Split `measurements` into those that describe THESE bytes and the stale/unbound ones.  Returns (fresh {constraint: result}, stale [{constraint, measured_sha256, current_sha256}], missing [constraint])."""
    fresh, stale = {}, []
    ms = measurements or {}
    for c in CONSTRAINTS:
        m = ms.get(c)
        if m is None:
            continue
        s = m.get("candidate_sha256")
        if s != candidate_sha256:
            stale.append({"constraint": c, "measured_sha256": s, "current_sha256": candidate_sha256})
        else:
            fresh[c] = m
    return fresh, stale, [c for c in CONSTRAINTS if c not in ms]


def _scalarise(m: Mapping, keep=("reason", "problem", "problems", "status")) -> dict:
    out = {}
    for k, v in m.items():
        if k in keep or isinstance(v, (int, float, str, bool)) or (isinstance(v, (list, tuple)) and len(v) <= 6 and all(isinstance(x, (int, float, str)) for x in v)):
            out[k] = v
    return out


def _failing(per: Mapping[str, Mapping]) -> list:
    return [{"constraint": c, "status": per[c]["status"], **{k: v for k, v in _scalarise(per[c]).items() if k != "status"}} for c in CONSTRAINTS if c in per and per[c]["status"] not in ("PASS", "NOT_APPLICABLE")]


def _decide(per: Mapping[str, Mapping]) -> bool:
    """All six PASS; NOT_APPLICABLE only with a stated reason, and not for all six."""
    na = [c for c in CONSTRAINTS if per[c]["status"] == "NOT_APPLICABLE"]
    if len(na) == len(CONSTRAINTS) or any(not per[c].get("reason") for c in na):
        return False
    return all(per[c]["status"] in ("PASS", "NOT_APPLICABLE") for c in CONSTRAINTS)


# ---- the standard revalidator: the M2 checks as the five geometry constraints ------------------------------------------------------------------------------------------------------------------------------------------
def _agg(results, label):
    st = [r["status"] for r in results.values()]
    if all(s == "NOT_APPLICABLE" for s in st):
        return {"status": "NOT_APPLICABLE", "reason": "; ".join(r.get("reason", "") for r in results.values()), "parts": results}
    return {"status": IC.combine(list(results.values())), "parts": results}


def standard_revalidator(intent, BV, BF, parts, *, sash_intent="auto", contract=None, rigid_regions: Mapping[str, Mapping] | None = None) -> Callable[[Candidate], dict]:
    """anchors = waistband + cuff; envelope = width + fitted standoff; openings; layer_order; rigidity = every rigid region the record declares (`rigid_regions[id] = {"idx": vertex indices | None, "reference_V": last valid bytes,
    "expect_seated": bool}`; a declared rigid region with no spec is UNMEASURED; a record without rigid regions is NOT_APPLICABLE).  cumulative_displacement is the ledger's own and is not produced here."""
    declared = [r["id"] for r in intent.get("regions", []) if "rigid" in r.get("behavior_classes", [])]
    exclude = [spec["idx"] for spec in (rigid_regions or {}).values() if spec.get("idx") is not None]

    def run(cand: Candidate) -> dict:
        ctx = IC.Context(intent, BV, BF, parts, cand.V, cand.F)
        sash = sash_intent
        if sash == "auto":
            import json
            p = IC.INTENT_DIR / "sash.json"
            sash = json.loads(p.read_text(encoding="utf-8")) if p.is_file() and intent.get("identity", {}).get("item_id") == "trousers" else None
        out = {"anchors": _agg({"waistband": IC.check_waistband(ctx, sash), "cuff": IC.check_cuff(ctx)}, "anchors"),
               "envelope": _agg({"width": IC.check_width(ctx, contract), "standoff": IC.check_standoff(ctx)}, "envelope"),
               "openings": IC.check_openings(ctx),
               "layer_order": IC.check_layer_order(ctx, exclude_idx=np.concatenate(exclude) if exclude else None)}
        if not declared:
            out["rigidity"] = {"status": "NOT_APPLICABLE", "reason": "the intent record declares no rigid region"}
        else:
            rs = {}
            for rid in declared:
                spec = (rigid_regions or {}).get(rid)
                rs[rid] = IC.check_rigid_region(ctx, rid, None if spec is None else spec.get("reference_V"), None if spec is None else spec.get("idx"), expect_seated=bool(spec and spec.get("expect_seated"))) if spec \
                    else {"status": "UNMEASURED", "problem": "rigid region %r has no reference/spec" % rid}
            out["rigidity"] = _agg(rs, "rigidity")
        for v in out.values():
            v["candidate_sha256"] = ctx.sha
        return out

    return run


# ---- feasibility ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@dataclass
class Band:
    """One constraint on a one-dimensional quantity h(z) (e.g. a half-width): lo(z) <= h(z) <= hi(z) on the grid z (NaN = no bound there)."""
    name: str
    z: np.ndarray
    lo: np.ndarray | None = None
    hi: np.ndarray | None = None


@dataclass
class Infeasible:
    code: str = "INFEASIBLE"
    kind: str = ""
    z: float | None = None
    conflicts: list = field(default_factory=list)
    detail: str = ""

    @property
    def status(self):
        return INFEASIBLE


def lipschitz_feasibility(bands: Sequence[Band], slope: float | None = None, grid=None) -> Infeasible | None:
    """Is there a function h(z) inside every band at every grid height, with |dh/dz| <= slope?  (slope None: only the pointwise intersection.)  Forward interval propagation is exact for 1-D: the reachable interval at each height is
    [max(LO, prev.lo - slope*dz), min(HI, prev.hi + slope*dz)]; the first empty interval is the infeasibility and the bands that supply its two ends (traced to the height they came from) are the CONFLICT.  Returns None when feasible."""
    z = np.asarray(grid if grid is not None else bands[0].z, float)
    n = len(z)
    LO, HI = np.full(n, -np.inf), np.full(n, np.inf)
    lo_n, hi_n = [None] * n, [None] * n
    for b in bands:
        zb = np.asarray(b.z, float)
        for arr, vec, nm, better in ((LO, b.lo, lo_n, np.greater), (HI, b.hi, hi_n, np.less)):
            if vec is None:
                continue
            v = np.interp(z, zb, np.asarray(vec, float), left=np.nan, right=np.nan)
            ok = np.isfinite(v) & (z >= zb.min() - 1e-12) & (z <= zb.max() + 1e-12)
            idx = np.where(ok & better(v, arr))[0]
            arr[idx] = v[idx]
            for i in idx:
                nm[i] = b.name
    lo, hi, lo_src, hi_src = -np.inf, np.inf, None, None
    for i in range(n):
        if i and slope is not None:
            dz = abs(z[i] - z[i - 1])
            lo_c, hi_c = lo - slope * dz, hi + slope * dz
        else:
            lo_c, hi_c = -np.inf, np.inf
        lo_i, lo_s = (LO[i], lo_n[i]) if LO[i] >= lo_c else (lo_c, lo_src)
        hi_i, hi_s = (HI[i], hi_n[i]) if HI[i] <= hi_c else (hi_c, hi_src)
        if lo_i > hi_i + 1e-12:
            conf = []
            for nm, side, val in ((lo_s, "lower bound", lo_i), (hi_s, "upper bound", hi_i)):
                conf.append({"constraint": nm, "side": side, "value": float(val)})
            conf[0]["gap"] = conf[1]["gap"] = float(lo_i - hi_i)
            return Infeasible(kind="lipschitz" if slope is not None else "pointwise", z=float(z[i]), conflicts=conf,
                              detail="no h(z) satisfies %s (lower bound %.4f) and %s (upper bound %.4f) at z=%.4f%s; the gap is %.4f" % (lo_s, lo_i, hi_s, hi_i, z[i], "" if slope is None else " with |dh/dz| <= %.3f" % slope, lo_i - hi_i))
        lo, hi, lo_src, hi_src = lo_i, hi_i, lo_s, hi_s
    return None


def sheet_vs_cap_bands(BV, BF, parts, lm_frame, zone_start, *, cap_mm=8.0, hug_mm=None, contract=None, z_lo=None, z_hi=None, dz=0.002, side="L"):
    """The f4 design conflict as bands on ONE side's half-width h(z), all in the body's frame (BV already framed):
         'T14 sheet profile'   z <  zone_start : [sheet - tol, max(sheet + tol, body + hug + tol)]    (TI.billow_sheet_profile; sheet scaled by this body's leg)
         'fitted cap T7/T8/T10b' z >= zone_start : [body, body + cap]
    plus the caller's slope limit (T11: TI.SLOPE_LIMIT).  Where the sheet's lower edge is more than `cap` wider than the body at the zone start, no h(z) exists: the garment shelves.  Returns [Band, Band]."""
    from tools.phase import b2_sheet_profile as SHEET
    from tools.phase import silhouette as SIL
    from tools.phase import trousers_instruments as TI
    c = contract or SHEET.load_contract()
    hug = (TI.HUG_MM if hug_mm is None else hug_mm) / 1000.0
    z_lo = lm_frame["z_cuff"] + 0.121 * lm_frame["leg"] if z_lo is None else z_lo
    z_hi = lm_frame["z_cuff"] + 1.2 * lm_frame["leg"] if z_hi is None else z_hi
    zs = np.round(np.arange(z_lo, z_hi, dz), 4)
    keep = np.zeros(len(BV), bool)
    for n in TI.KEEP_PARTS:
        keep |= parts[n]
    ext = SIL.slice_extents(BV, np.asarray(BF)[keep[BF].all(1)], zs)
    B = TI._dirs(ext)[side]
    hw, u = SHEET.sheet_at(c, (zs - lm_frame["z_cuff"]) / lm_frame["leg"])
    sheet, tol = hw * lm_frame["leg"], SHEET.tolerance_leg(c, hw, u) * lm_frame["leg"]
    below = zs < zone_start
    t14_lo = np.where(below, sheet - tol, np.nan)
    t14_hi = np.where(below, np.maximum(sheet + tol, np.where(np.isfinite(B), B + hug + tol, -np.inf)), np.nan)
    cap_lo = np.where(~below, B, np.nan)
    cap_hi = np.where(~below, B + cap_mm / 1000.0, np.nan)
    return [Band("T14 sheet profile (billow zone)", zs, t14_lo, t14_hi), Band("fitted-zone cap T7/T8/T10b (body + %g mm)" % cap_mm, zs, cap_lo, cap_hi)]


# ---- the ledger ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
@dataclass
class RepairRequest:
    kind: str                                    # "local" | "route"
    repair: Callable[[Candidate], Candidate] | None = None
    stage: str = ""                              # the stage the repair acts at (evidence for earliest_responsible_stage)
    description: str = ""
    stages: Sequence[tuple] = ()                 # extra (name, fn(candidate) -> candidate) applied after `repair`, e.g. a writer's post-fit pass; every one is part of the FINAL bytes
    route: str = ""
    tags: Sequence[str] = ()
    paid: bool = False
    credits: float = 0
    authorized_by: str = ""                      # route reconsideration: the technical authority (Lead / Fable)
    basis: Sequence[str] = ()                    # route reconsideration: what the reconsideration rests on (R3: no unrun research track)
    claimed_measurements: Mapping | None = None  # measurements the repair says it took (on whatever bytes it had then); checked against the final bytes
    run_id: str = ""                             # the writer run this attempt launches (Chronicle run_started run_id), so the durable count never counts it twice
    bands: Sequence[Band] = ()                   # the fit being asked for, as bands; infeasible bands are answered INFEASIBLE, the repair is not run
    slope: float | None = None


@dataclass
class Trial:
    n: int
    kind: str
    stage: str
    description: str
    candidate: Candidate
    sha256: str
    status: str
    measurements: dict
    failing: list
    stale: list = field(default_factory=list)
    note: str = ""


@dataclass
class RepairResult:
    status: str
    reason: str = ""
    trial: Trial | None = None
    packet: dict | None = None
    infeasible: Infeasible | None = None
    measurements: dict | None = None


# ---- durable state: the allowance is keyed by (product, component, lineage) and rebuilt from records, never from memory --------------------------------------------------------------------------------------------------
DISPOSITION_SCHEMA = "af-r6-disposition/1"
WRITER_SCRIPTS = ("tools/phase/s6t_run.py",)
APPLIED = "APPLIED"


def valid_dispositions(rows) -> list:
    """Disposition rows whose file still exists with the recorded bytes (fail closed: a missing or edited disposition authorizes nothing)."""
    from pathlib import Path
    out = []
    for r in rows:
        if r.get("kind") == "disposition":
            p = Path(r["path"])
            if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == r["file_sha256"]:
                out.append(r)
    return out


def derive_state(rows, events, *, baseline_seq, local_cap, route_cap, ledger_id0, writer_scripts=WRITER_SCRIPTS) -> dict:
    """The allowance state, DERIVED from durable records only: `rows` (this ledger's store rows for one product/component/lineage) and `events` (a callable returning the Chronicle's events, or None).  Shared by RepairLedger
    and the launch gate, so a writer launch and a repair attempt can never disagree about how much of the allowance is left."""
    cyc = {"index": 0, "ledger_id": ledger_id0, "start_seq": baseline_seq, "local_cap": local_cap, "route_cap": route_cap, "parent": None, "disposition": None}
    cycles = [cyc]
    for d in valid_dispositions(rows):
        cyc = {"index": len(cycles), "ledger_id": d["new_ledger_id"], "start_seq": d.get("start_seq", baseline_seq), "local_cap": d["local_repairs_remaining"], "route_cap": d["reconsiderations_remaining"],
               "parent": d["parent_ledger_id"], "disposition": d["path"]}
        cycles.append(cyc)
    counted: dict = {}
    if events is not None:
        for e in events():
            rid = str(e.get("run_id", ""))
            if e.get("event_type") == "run_started" and any(rid.startswith(w) for w in writer_scripts) and e.get("seq", 0) > (cyc["start_seq"] or 0):
                counted[rid] = "local"
    for r in rows:
        if r.get("ledger_id") != cyc["ledger_id"]:
            continue
        if r["kind"] in ("attempt_started", "geometry_rerun"):
            counted[r.get("run_id") or r["row_id"]] = "route" if r.get("attempt_kind") == "route" else "local"
        elif r["kind"] == "route_event":
            counted[r["row_id"]] = "route"
    local_used = sum(1 for v in counted.values() if v == "local")
    route_used = sum(1 for v in counted.values() if v == "route")
    return {"ledger_id": cyc["ledger_id"], "cycle": cyc, "cycles": cycles, "local_used": local_used, "route_used": route_used, "local_cap": cyc["local_cap"], "route_cap": cyc["route_cap"],
            "exhausted": local_used >= cyc["local_cap"] and route_used >= cyc["route_cap"], "counted": sorted(counted), "rows": rows}


class AttemptStore:
    """Append-only JSONL of this ledger's own rows (attempt_started / geometry_rerun / route_event / intent_bound / disposition).  With no path it is in memory: NOT durable (`durable` is False);
    production passes a path under builds/_work/ so a new process reconstructs the same counts.  A row is written BEFORE the repair runs (write-ahead), so a crash mid-repair still consumes the attempt."""

    def __init__(self, path=None):
        from pathlib import Path
        self.path = Path(path) if path else None
        self._mem: list = []

    @property
    def durable(self) -> bool:
        return self.path is not None

    def read(self) -> list:
        import json
        if self.path is None:
            return list(self._mem)
        if not self.path.is_file():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def append(self, row: dict) -> dict:
        import json
        import uuid
        row = {"row_id": uuid.uuid4().hex[:12], **row}
        if self.path is None:
            self._mem.append(row)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
        return row


def chronicle_events_provider(repo_root, avatar_id: str = "lord-z") -> Callable[[], list]:
    """A callable returning the Chronicle's events (read fresh every call, so a run started by another process is counted)."""
    import json
    from pathlib import Path
    p = Path(repo_root) / "chronicle" / avatar_id / "events.jsonl"
    return lambda: [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()] if p.is_file() else []


def _truthy_paid(node) -> list:
    """Every key that names paid retry / credits / generation and is truthy, anywhere in a disposition."""
    hits = []
    if isinstance(node, Mapping):
        for k, v in node.items():
            if re.search(r"(paid|credit|generat|meshy|spend)", str(k), re.I) and v not in (False, None, 0, "", [], {}):
                hits.append(str(k))
            hits += _truthy_paid(v)
    elif isinstance(node, (list, tuple)):
        for v in node:
            hits += _truthy_paid(v)
    return hits


def validate_disposition(doc, *, product, component, lineage, current_ledger_id, file_sha256, rel_path, events, logical_key=None) -> tuple:
    """(problems, note_event).  A disposition authorizes a NEW bounded cycle only when it (1) has the right schema and names this product/component/lineage, (2) links the PARENT (exhausted) ledger and that link is the current
    ledger, (3) states the allowance explicitly (integers local_repairs_remaining and reconsiderations_remaining, 0..5, not both zero), (4) does not grant paid retry in any form, (5) is bound to a Chronicle note (by logical_key,
    or by that note's evidence_path naming this file) and, when the note carries disposition_sha256, to these bytes."""
    probs = []
    if not isinstance(doc, Mapping) or doc.get("schema") != DISPOSITION_SCHEMA:
        return ["schema is not %s" % DISPOSITION_SCHEMA], None
    for k, want in (("product", product), ("component", component), ("lineage", lineage)):
        if doc.get(k) != want:
            probs.append("%s %r is not this ledger's %r (the allowance is keyed by product/component/lineage)" % (k, doc.get(k), want))
    parent = (doc.get("parent_ledger") or {}).get("id") if isinstance(doc.get("parent_ledger"), Mapping) else None
    if not parent:
        probs.append("no parent_ledger.id: a disposition must link the exhausted ledger it continues")
    elif parent != current_ledger_id:
        probs.append("parent_ledger.id %r is not the current ledger %r" % (parent, current_ledger_id))
    al = doc.get("allowance") if isinstance(doc.get("allowance"), Mapping) else {}
    lr, rr = al.get("local_repairs_remaining"), al.get("reconsiderations_remaining")
    if not all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x <= 5 for x in (lr, rr)):
        probs.append("allowance.local_repairs_remaining and allowance.reconsiderations_remaining must both be stated as integers 0..5")
    elif lr == 0 and rr == 0:
        probs.append("an allowance of 0 and 0 authorizes nothing")
    paid = _truthy_paid(doc)
    if paid:
        probs.append("a disposition cannot grant paid retry or generation (%s)" % ", ".join(sorted(set(paid))))
    note = None
    if events is None:
        probs.append("no Chronicle events were supplied: the disposition cannot be bound to a note")
    else:
        for e in events:
            if logical_key:
                hit = e.get("logical_key") == logical_key
            else:
                ev_path = str(e.get("evidence_path") or "").replace("\\", "/")
                hit = bool(ev_path) and rel_path.endswith(ev_path)
            if hit:
                note = e
        if note is None:
            probs.append("no Chronicle note is bound to this disposition (logical_key %r / evidence_path %s)" % (logical_key, rel_path))
        elif note.get("disposition_sha256") not in (None, file_sha256):
            probs.append("the Chronicle note's disposition_sha256 is not these bytes")
    return probs, note


class RepairLedger:
    """One allowance per (product, component, lineage).  The counts are DERIVED on every use from durable records: the Chronicle's run_started rows for the writer scripts after the cycle's declared baseline seq, plus this
    ledger's own store rows (write-ahead attempts, declared geometry reruns, route events).  An intent-hash change is recorded as the single route reconsideration and never resets a count; a process restart reconstructs
    the same state; an exhausted allowance refuses every attempt (ESCALATE) until a valid disposition authorizes a new bounded cycle with a stated allowance and a link to the exhausted ledger."""

    def __init__(self, product: str, component: str, intent_sha256: str, lineage: str, *, baseline: Candidate, revalidate: Callable[[Candidate], dict],
                 displacement_zones: Callable[[Candidate], Mapping[str, np.ndarray]] | None = None, displacement_cap_mm: float | None = None, intent: Mapping | None = None,
                 constraint_stage: Mapping[str, str] | None = None, local_repairs_max: int | None = None, route_reconsiderations_max: int | None = None,
                 store: AttemptStore | None = None, chronicle_events: Callable[[], list] | None = None, baseline_seq: int | None = None, ledger_id: str | None = None,
                 writer_scripts: Sequence[str] = WRITER_SCRIPTS, disposition_path=None, disposition_logical_key: str | None = None):
        lim = ((intent or {}).get("qualification", {}) or {}).get("repair_limits", {}) if intent else {}
        if lim.get("paid_retry_authority") not in (False, None):
            raise ValueError("a repair ledger never carries paid-retry authority")
        if chronicle_events is not None and baseline_seq is None:
            raise ValueError("counting Chronicle run_started rows needs the declared baseline seq (rows after it count)")
        self.product, self.component, self.intent_sha256, self.lineage = product, component, intent_sha256, lineage
        self._lmax0 = int(local_repairs_max if local_repairs_max is not None else lim.get("local_repairs_max", 2))
        self._rmax0 = int(route_reconsiderations_max if route_reconsiderations_max is not None else lim.get("route_reconsiderations_max", 1))
        self.paid_retry_authority = False
        self.store = store or AttemptStore()
        self._events, self.baseline_seq, self.writer_scripts = chronicle_events, baseline_seq, tuple(writer_scripts)
        self._ledger_id0 = ledger_id or "rl-" + hashlib.sha256(("%s|%s|%s|0" % (product, component, lineage)).encode()).hexdigest()[:12]
        self._revalidate, self._zones, self._cap = revalidate, displacement_zones, displacement_cap_mm
        self.constraint_stage = dict(DEFAULT_CONSTRAINT_STAGE, **(constraint_stage or {}))
        self.baseline = baseline
        self.trials: list[Trial] = []
        self.refusals: list[dict] = []
        self.disposition_result = None
        if disposition_path is not None:
            self.disposition_result = self.apply_disposition(disposition_path, logical_key=disposition_logical_key)
        self._bind_intent()
        self._disp = DISP.Ledger(baseline.V)
        self._zone_masks = dict(displacement_zones(baseline)) if displacement_zones else None
        self.baseline_measurements = self.measure(baseline, self._disp, commit=True)
        self.baseline_ok = _decide(self.baseline_measurements)
        self.checkpoint: Candidate | None = baseline if self.baseline_ok else None
        self.checkpoint_label = "baseline" if self.baseline_ok else None

    # -- durable state -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def _rows(self) -> list:
        return [r for r in self.store.read() if (r.get("product"), r.get("component"), r.get("lineage")) == (self.product, self.component, self.lineage)]

    def _row(self, kind, **kw) -> dict:
        return self.store.append({"kind": kind, "product": self.product, "component": self.component, "lineage": self.lineage, "ledger_id": self._state()["ledger_id"], "intent_hash": self.intent_sha256, **kw})

    @staticmethod
    def _valid_dispositions(rows) -> list:
        return valid_dispositions(rows)

    def _state(self) -> dict:
        return derive_state(self._rows(), self._events, baseline_seq=self.baseline_seq, local_cap=self._lmax0, route_cap=self._rmax0, ledger_id0=self._ledger_id0, writer_scripts=self.writer_scripts)

    @property
    def local_used(self) -> int:
        return self._state()["local_used"]

    @property
    def route_used(self) -> int:
        return self._state()["route_used"]

    @property
    def local_max(self) -> int:
        return self._state()["local_cap"]

    @property
    def route_max(self) -> int:
        return self._state()["route_cap"]

    @property
    def ledger_id(self) -> str:
        return self._state()["ledger_id"]

    def _bind_intent(self):
        """The first binding is recorded; a later DIFFERENT intent hash is itself the route reconsideration (one row consuming the single reconsideration).  Counts are never reset."""
        hashes = [r["intent_hash"] for r in self._rows() if r.get("intent_hash")]
        if not hashes:
            self._row("intent_bound")
        elif hashes[-1] != self.intent_sha256:
            self._row("route_event", cause="INTENT_HASH_CHANGE", previous_intent_hash=hashes[-1])

    def record_geometry_rerun(self, run_id: str, note: str = "") -> dict:
        """Declare a geometry-writing rerun that has no Chronicle run_started row (e.g. a post-fit repost): it counts as one local attempt."""
        return self._row("geometry_rerun", run_id=run_id, attempt_kind="local", note=note)

    def record_route_event(self, cause: str, note: str = "") -> dict:
        """Declare a route reconsideration that happened outside this ledger (e.g. f3's registration change, r6-reconciliation.md): it consumes the single reconsideration."""
        return self._row("route_event", cause=cause, note=note)

    def apply_disposition(self, path, logical_key: str | None = None):
        """Validate a disposition file and, only when the current allowance is exhausted and the disposition is valid, open the next bounded cycle.  Returns a RepairResult: APPLIED or REFUSED (with every problem)."""
        import json
        from pathlib import Path
        p = Path(path)
        st = self._state()
        if not p.is_file():
            return self._refuse_disp("the disposition file does not exist: %s" % p)
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        try:
            doc = json.loads(raw.decode("utf-8"))
        except ValueError as exc:
            return self._refuse_disp("the disposition is not JSON: %s" % exc)
        if not st["exhausted"]:
            return self._refuse_disp("the current allowance is not exhausted (local %d/%d, route %d/%d): a disposition authorizes a new cycle only after it is" % (st["local_used"], st["local_cap"], st["route_used"], st["route_cap"]))
        if any(r.get("kind") == "disposition" and r.get("file_sha256") == sha for r in st["rows"]):
            return self._refuse_disp("this disposition (sha256 %s) was already applied: it authorizes one cycle" % sha[:12])
        events = self._events() if self._events is not None else None
        probs, note = validate_disposition(doc, product=self.product, component=self.component, lineage=self.lineage, current_ledger_id=st["ledger_id"], file_sha256=sha, rel_path=p.as_posix(), events=events,
                                           logical_key=logical_key)
        if probs:
            return self._refuse_disp("; ".join(probs))
        al = doc["allowance"]
        new_id = doc.get("ledger_id") or "rl-" + hashlib.sha256(("%s|%s|%s|%d" % (self.product, self.component, self.lineage, len(st["cycles"]))).encode()).hexdigest()[:12]
        start = al.get("counting_baseline_seq", doc.get("counting_baseline_seq", note.get("seq")))
        self.store.append({"kind": "disposition", "product": self.product, "component": self.component, "lineage": self.lineage, "ledger_id": st["ledger_id"], "intent_hash": self.intent_sha256, "path": str(p),
                           "file_sha256": sha, "parent_ledger_id": st["ledger_id"], "new_ledger_id": new_id, "local_repairs_remaining": al["local_repairs_remaining"],
                           "reconsiderations_remaining": al["reconsiderations_remaining"], "start_seq": start, "chronicle_logical_key": note.get("logical_key"), "chronicle_seq": note.get("seq")})
        return RepairResult(APPLIED, "cycle %s opened (parent %s): %d local, %d reconsideration(s)" % (new_id, st["ledger_id"], al["local_repairs_remaining"], al["reconsiderations_remaining"]))

    def _refuse_disp(self, why: str) -> "RepairResult":
        self.refusals.append({"code": "DISPOSITION_REFUSED", "reason": why})
        return RepairResult(REFUSED, "DISPOSITION_REFUSED: " + why)

    # -- measurement -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def measure(self, cand: Candidate, disp: "DISP.Ledger", commit: bool = False, step_name: str = "repair") -> dict:
        """The six constraints on THESE bytes, together.  Every returned measurement names cand.sha256."""
        sha = cand.sha256
        raw = dict(self._revalidate(cand))
        fresh, stale, _ = validate_measurements(sha, raw)
        per = dict(fresh)
        for s in stale:
            per[s["constraint"]] = {"status": "UNMEASURED", "problem": "the revalidator's measurement named other bytes (%s)" % s["measured_sha256"], "candidate_sha256": sha, "stale": True}
        per["cumulative_displacement"] = self._displacement(cand, disp, commit, step_name)
        for c in CONSTRAINTS:
            per.setdefault(c, {"status": "UNMEASURED", "problem": "nothing measured this constraint on these bytes", "candidate_sha256": sha})
        return {c: per[c] for c in CONSTRAINTS}

    def _displacement(self, cand: Candidate, disp, commit, step_name) -> dict:
        sha = cand.sha256
        if self._zone_masks is None or self._cap is None:
            return {"status": "UNMEASURED", "problem": "no displacement zones or cap were given", "candidate_sha256": sha}
        if cand.V.shape != self.baseline.V.shape:
            return {"status": "UNMEASURED", "problem": "the vertex count changed (%d -> %d): the cumulative ledger is per topology" % (len(self.baseline.V), len(cand.V)), "candidate_sha256": sha}
        d = disp if commit else copy.deepcopy(disp)
        d.step(step_name, cand.V)
        rep = d.report(self._zone_masks, cap_mm=self._cap)
        zones = {k: {kk: vv for kk, vv in v.items()} for k, v in rep["zones"].items()}
        return {"status": "PASS" if rep["pass"] else "FAIL", "cap_mm": self._cap, "zones": zones, "steps": rep["steps"], "max_net_mm": max((z.get("max_net_mm", 0.0) for z in zones.values()), default=0.0),
                "max_path_mm": max((z.get("max_path_mm", 0.0) for z in zones.values()), default=0.0), "candidate_sha256": sha}

    # -- the budget and the refusals ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def _refuse(self, req: RepairRequest, code: str, why: str) -> RepairResult:
        rec = {"code": code, "reason": why, "kind": req.kind, "route": req.route}
        self.refusals.append(rec)
        return RepairResult(REFUSED, "%s: %s" % (code, why))

    @property
    def working(self) -> Candidate:
        """Where the next repair starts: the last valid checkpoint, else the baseline.  A failed trial is never a starting point."""
        return self.checkpoint if self.checkpoint is not None else self.baseline

    def remaining(self) -> dict:
        st = self._state()
        return {"local": max(0, st["local_cap"] - st["local_used"]), "route": max(0, st["route_cap"] - st["route_used"])}

    def attempt(self, req: RepairRequest) -> RepairResult:
        # 1. never a paid retry
        if req.paid or (req.credits or 0) > 0 or _PAID.search(req.route or "") or any(_PAID.search(t) for t in req.tags):
            return self._refuse(req, "PAID_ROUTE_REFUSED", "a repair ledger has no paid-retry authority (paid=%s, credits=%s, route=%r, tags=%s)" % (req.paid, req.credits, req.route, list(req.tags)))
        if req.kind not in ("local", "route"):
            return self._refuse(req, "UNKNOWN_KIND", "kind must be 'local' or 'route'")
        if req.repair is None:
            return self._refuse(req, "NO_REPAIR", "the request carries no repair callable")
        if req.kind == "route":
            if not (req.authorized_by or "").strip():
                return self._refuse(req, "ROUTE_NOT_AUTHORIZED", "a route reconsideration needs a named technical authority")
            if not req.route:
                return self._refuse(req, "ROUTE_NOT_NAMED", "a route reconsideration names the route")
            if any(_UNRUN.search(b) for b in req.basis):
                return self._refuse(req, "UNRUN_TRACK_BASIS", "an unrun research track (PRX-4..9) is context, never gate authority (R3)")
        # 2. the budget, recounted from the durable records (Chronicle run_started rows + this ledger's store), never from memory
        st = self._state()
        if st["exhausted"]:
            self.refusals.append({"code": "EXHAUSTED_NO_DISPOSITION", "kind": req.kind, "reason": "the allowance of ledger %s is exhausted (local %d/%d, route %d/%d) and no disposition authorizes another cycle" % (st["ledger_id"], st["local_used"], st["local_cap"], st["route_used"], st["route_cap"])})
            return RepairResult(ESCALATE, "EXHAUSTED_NO_DISPOSITION: no further attempt is allowed without a disposition", packet=self.packet("ALLOWANCE_EXHAUSTED_NO_DISPOSITION"))
        used, cap = (st["local_used"], st["local_cap"]) if req.kind == "local" else (st["route_used"], st["route_cap"])
        if used >= cap:
            self.refusals.append({"code": "BUDGET_EXHAUSTED", "kind": req.kind, "reason": "%s budget used (%d/%d)" % (req.kind, used, cap)})
            return RepairResult(ESCALATE, "BUDGET_EXHAUSTED: no further %s repair is allowed" % req.kind, packet=self.packet("%s_REPAIR_BUDGET_EXHAUSTED" % req.kind.upper()))
        # 3. an impossible requested fit is answered, not attempted, and not relaxed
        if req.bands:
            inf = lipschitz_feasibility(req.bands, req.slope)
            if inf is not None:
                self.refusals.append({"code": "INFEASIBLE", "kind": req.kind, "conflicts": inf.conflicts, "z": inf.z})
                return RepairResult(INFEASIBLE, inf.detail, infeasible=inf, packet=self.packet("INFEASIBLE_REQUEST", infeasible=inf))
        # 4. run the repair on the checkpoint, then every later stage, THEN measure the final bytes
        start = self.working
        self._row("attempt_started", attempt_kind=req.kind, run_id=req.run_id or None, stage=req.stage, description=req.description)          # write-ahead: a crash mid-repair still consumes the attempt
        n = len(self.trials) + 1
        cand = req.repair(Candidate(start.V.copy(), start.F.copy(), start.label))
        for name, fn in req.stages:
            cand = fn(Candidate(cand.V.copy(), cand.F.copy(), cand.label))
        if not isinstance(cand, Candidate):
            raise TypeError("a repair must return a Candidate")
        sha = cand.sha256
        fresh_claims, stale_claims, _ = validate_measurements(sha, req.claimed_measurements)
        meas = self.measure(cand, self._disp, commit=False)
        failing = _failing(meas)
        if sha == start.sha256:
            status, note = REJECTED, "NO_CHANGE: the repair returned the bytes it was given"
        elif stale_claims:
            status, note = INVALID_STALE, "measurements taken on earlier bytes were claimed for the final bytes: %s" % ", ".join(s["constraint"] for s in stale_claims)
        elif _decide(meas):
            status, note = ACCEPTED, ""
        else:
            status, note = REJECTED, ""
        trial = Trial(n, req.kind, req.stage, req.description, cand, sha, status, meas, failing, stale_claims, note)
        self.trials.append(trial)
        if status == ACCEPTED:
            self._disp.step("repair", cand.V) if cand.V.shape == self.baseline.V.shape else None
            self.checkpoint, self.checkpoint_label = cand, "trial %d" % n
        return RepairResult(status, note, trial=trial, measurements=meas)

    # -- evidence ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def earliest_responsible_stage(self) -> str:
        idx = []
        for t in self.trials:
            for f in t.failing:
                st = self.constraint_stage.get(f["constraint"])
                if st in STAGE_ORDER:
                    idx.append(STAGE_ORDER.index(st))
        base = [self.constraint_stage.get(f["constraint"]) for f in _failing(self.baseline_measurements)]
        idx += [STAGE_ORDER.index(s) for s in base if s in STAGE_ORDER]
        return STAGE_ORDER[min(idx)] if idx else "UNDETERMINED"

    def packet(self, reason: str, infeasible: Infeasible | None = None) -> dict:
        st = self._state()
        ihs = []
        for r in st["rows"]:
            if r.get("intent_hash") and (not ihs or ihs[-1] != r["intent_hash"]):
                ihs.append(r["intent_hash"])
        durable = {"ledger_id": st["ledger_id"], "parent_ledger_id": st["cycle"]["parent"], "cycle": st["cycle"]["index"], "disposition": st["cycle"]["disposition"], "store_durable": self.store.durable,
                   "counted_runs": st["counted"], "intent_hash_history": ihs, "route_events": [r for r in st["rows"] if r.get("kind") == "route_event"],
                   "attempts_recorded": [{"kind": r["kind"], "attempt_kind": r.get("attempt_kind"), "intent_hash": r.get("intent_hash"), "run_id": r.get("run_id"), "stage": r.get("stage")}
                                         for r in st["rows"] if r.get("kind") in ("attempt_started", "geometry_rerun")]}
        return {"durable": durable, "schema": SCHEMA, "status": INFEASIBLE if infeasible else ESCALATE, "reason": reason, "product": self.product, "component": self.component, "intent_sha256": self.intent_sha256,
                "lineage": self.lineage, "paid_retry_authority": False,
                "budget": {"local_used": self.local_used, "local_max": self.local_max, "route_used": self.route_used, "route_max": self.route_max},
                "candidate_sha256s": {"baseline": self.baseline.sha256, "checkpoint": None if self.checkpoint is None else self.checkpoint.sha256, "trials": [t.sha256 for t in self.trials]},
                "baseline_failing": _failing(self.baseline_measurements),
                "attempts": [{"n": t.n, "kind": t.kind, "stage": t.stage, "description": t.description, "candidate_sha256": t.sha256, "status": t.status, "failing_constraints": t.failing, "stale_claims": t.stale, "note": t.note}
                             for t in self.trials],
                "refusals": list(self.refusals), "earliest_responsible_stage": self.earliest_responsible_stage(),
                "last_valid_checkpoint": None if self.checkpoint is None else {"label": self.checkpoint_label, "candidate_sha256": self.checkpoint.sha256},
                "infeasible": None if infeasible is None else {"kind": infeasible.kind, "z": infeasible.z, "conflicts": infeasible.conflicts, "detail": infeasible.detail},
                "next": "the Lead decides: a technically-authorized route reconsideration (if one remains), a change of target, or Gary; this ledger never relaxes a constraint and never spends"}


def fitted_zone_masks(intent, ctx_factory_cand: Candidate, BV, BF, parts) -> dict:
    """The displacement-cap zone of the record (fitted waistband, from its leg-unit start to the rim anchor) as a vertex mask over the BASELINE candidate (by index): {'fitted': mask}.  Only the fitted zone is capped by the record (ruling 3: the other zones are gated by their own constraints), so it is the only zone returned."""
    ctx = IC.Context(intent, BV, BF, parts, ctx_factory_cand.V, ctx_factory_cand.F)
    reg = next(r for r in intent["regions"] if r.get("zone_kind") == "fitted_waistband")
    z0 = ctx.leg_z(reg["extent"]["from"]["value"])
    m = ctx.Vf[:, 2] >= z0
    return {"fitted": m}


def displacement_cap_mm(intent) -> float | None:
    for r in intent.get("regions", []):
        for c in r.get("constraints", []):
            if c.get("kind") == "cumulative_displacement_cap" and isinstance(c.get("limit", {}).get("value"), (int, float)) and c["limit"].get("unit") == "mm":
                return float(c["limit"]["value"])
    return None
