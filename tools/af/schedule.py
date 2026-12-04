"""The continuous frontier: probe, reconcile, collect, refill, launch.

    HANDOFF -> COMPILE -> DAG -> CAPACITY -> MAX SAFE FRONTIER
            -> LAUNCH -> MONITOR -> CONTINUOUS REFILL -> INTEGRATE
            -> HUMAN BOUNDARY

THIS IS NOT ANOTHER ORCHESTRATOR. The launch fabric already exists and
works; this is a scheduler OVER it. Everything below reuses, by import:

    wave.prepare_wave / wave.launch / wave.preflight   claim + spawn
    wave.worker_argv                                   both backends
    broker.*                                           lane lifecycle
    manifest.diff_scope_violations / namespace_conflicts   scope truth
    laneresult.classify                                lane reports
    plan.reconcile / plan.frontier                     what may run
    capacity.probe                                     what the box has

Nothing here re-implements any of those, and nothing here decides
anything a human owns.

WHY THE WAVE BARRIER WAS THE WHOLE DEFECT
------------------------------------------
`wave.launch` already took `wait=True` and already honoured it. The CLI
simply never exposed `--no-wait`, so every launch blocked until the
SLOWEST lane in the batch exited. That is batch behaviour enforced by a
missing flag: three fast lanes finished, their worker slots stayed
empty, and the Lead waited on the fourth before it could even think
about launching more. One flag removes the barrier; this module is what
uses the removed barrier for something.

A FINISHED WORKER TRIGGERS SCHEDULING IMMEDIATELY. `cycle()` is the
whole scheduling step and it is safe to call at any time — after a
notification, on an interval, or by hand. It is idempotent in the sense
that matters: it reconciles from evidence first, so calling it twice
never launches the same lane twice.

WHAT IT REFUSES TO DO
---------------------
It never integrates, merges, promotes, or records a visual approval. A
lane that finishes is classified ACCEPT / PARTIAL / REJECT / SUPERSEDED
and its locks are released; MERGING is the Lead's, and the aesthetic
gate is Gary's. `WAITING_HUMAN` is per-avatar and never per-factory:
while Gary wears one avatar, every non-conflicting lane on the other
two keeps moving.

SYNTHESIZED WAVES (a stated assumption, not a hidden one)
----------------------------------------------------------
`prepare_wave` and `launch` resolve a wave by id from
`agents/waves/<id>.json`, so a scheduler that launches a computed
frontier must write that file. This module writes ONLY files named
`sched-<plan-id>-<run>-<backend>.json`, refuses to touch any wave
document it did not author, and writes nothing at all under
`--dry-run`. It never edits a hand-authored wave.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import broker  # noqa: E402
import capacity as cap  # noqa: E402
import laneresult  # noqa: E402
import manifest as af  # noqa: E402
import plan as planmod  # noqa: E402
import providerhealth as ph  # noqa: E402
import wave as W  # noqa: E402
import workertelemetry as wt  # noqa: E402

REPO_ROOT = af.REPO_ROOT

#: Where the answer to "why is that slot idle?" is written every cycle.
FLEET_NAMESPACE = "builds/_agents/_fleet/"
FLEET_FILE = "fleet.json"

#: Only wave documents whose id starts with this are ours to write or
#: overwrite. A hand-authored wave is never touched.
SYNTHESIZED_PREFIX = "sched-"

#: Default budget, stated rather than inferred. The caller overrides
#: every one of these on the command line.
DEFAULT_MAX_WORKERS = 8
DEFAULT_INTERVAL = 60

#: RAM a HEAVY lane is assumed to want, in MB. This is the ONE policy
#: number in the scheduler and it lives here, in the open, rather than
#: inside `capacity.py` — a measurement module that also judged would be
#: a module nobody could audit. Blender authoring on this machine has
#: been measured at well under this; it is deliberately pessimistic
#: because the cost of one too-few heavy lane is a slower wave and the
#: cost of one too-many is a swapping machine.
HEAVY_RAM_MB = 6000
HEAVY_VRAM_MIB = 2500

#: Verdicts this module may reach about a finished lane. It reaches none
#: of them about a human question.
ACCEPT, PARTIAL, REJECT, SUPERSEDED, HOLD = (
    "ACCEPT", "PARTIAL", "REJECT", "SUPERSEDED", "HOLD")


class ScheduleError(Exception):
    """A refusal, with the reason attached."""


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------------------------------------------------------------------------
# Budget — measurement in, policy out. The only place they meet.
# ---------------------------------------------------------------------------

def budget(probe: dict, plan_doc: dict | None = None,
           max_workers: int = DEFAULT_MAX_WORKERS,
           backends: dict | None = None) -> dict:
    """Turn a `capacity.probe()` into the numbers `plan.frontier` reads.

    UNMEASURED FAILS CLOSED FOR HEAVY WORK AND OPEN FOR LIGHT WORK. If
    VRAM could not be read, `heavy_slots` is 0 — a heavy lane launched
    against an unknown GPU is how a machine ends up swapping. Light
    lanes are unaffected, because refusing to run pure-Python work over
    an unreadable GPU would be a false RESOURCE_BLOCKED of exactly the
    kind this fabric exists to avoid.
    """
    ram = probe.get("ram") or {}
    vram = probe.get("vram") or {}
    workers = probe.get("workers") or {}

    ram_free = ram.get("free_mb")
    vram_free = vram.get("free_mib")

    if ram_free is None or vram_free is None:
        heavy_slots = 0
        heavy_why = (f"heavy work needs measured headroom; ram source "
                     f"{ram.get('source')!r}, vram source "
                     f"{vram.get('source')!r}")
    else:
        by_ram = int(ram_free // HEAVY_RAM_MB)
        by_vram = int(vram_free // HEAVY_VRAM_MIB)
        heavy_slots = max(min(by_ram, by_vram), 0)
        heavy_why = (f"min(ram {ram_free} MB / {HEAVY_RAM_MB} = {by_ram}, "
                     f"vram {vram_free} MiB / {HEAVY_VRAM_MIB} = {by_vram})")

    live = workers.get("live")
    live_workers = live if isinstance(live, int) else 0

    live_heavy = 0
    if plan_doc:
        live_heavy = sum(
            1 for t in plan_doc.get("tasks") or []
            if t.get("state") in planmod.IN_FLIGHT_STATES
            and (t.get("resource_profile") or {}).get("class") == "HEAVY")

    return {
        "worker_slots": max_workers,
        "live_workers": live_workers,
        "heavy_slots": heavy_slots,
        "live_heavy": live_heavy,
        "backends": dict(backends or {"claude": True, "cursor": True}),
        "locks_held": {},
        "why": {"heavy_slots": heavy_why,
                "live_workers": workers.get("source"),
                "ram": ram.get("source"), "vram": vram.get("source")},
        "measured_utc": probe.get("utc"),
    }


# ---------------------------------------------------------------------------
# Collect — verify a finished lane against evidence, then release it
# ---------------------------------------------------------------------------

def verify_task(task_id: str, repo_root: Path = REPO_ROOT) -> dict:
    """ACCEPT / PARTIAL / REJECT / SUPERSEDED / HOLD, from evidence.

    Every input is a fact on disk: the broker's completion record, the
    real `base..completion` diff, the declared required_outputs, and the
    lane's own `result.json` read through `laneresult.classify`. The
    lane's self-assessment is READ, never trusted on its own — a lane
    that says DELIVERED while its diff left its owned paths is REJECT,
    and it is the diff that decides.
    """
    row = {"task_id": task_id, "verdict": HOLD, "reasons": [],
           "outcome": None, "conformance": None, "completion_commit": None,
           "scope_violations": [], "missing_outputs": []}
    try:
        m, _path = broker.load_task(task_id, repo_root)
    except (broker.BrokerError, af.TaskManifestError, OSError,
            ValueError) as exc:
        row["reasons"].append(f"manifest unreadable: {exc}")
        return row

    if m.get("integration_status") == "integrated":
        # A FIELD IN THE MANIFEST IS A CLAIM. This returned ACCEPT before
        # any disposition was consulted, so writing one word into a
        # manifest was enough to skip every evidence check downstream.
        # Scoped to E0 lanes so a cutoff-legacy lane reads byte for byte
        # as it always did.
        # HOLD, NOT A RAISE. verify_task's contract is a row carrying a
        # verdict; raising here would crash a whole scheduling pass over
        # one lane, which is the failure mode that gets guards removed.
        from factory.fidelity import e0quarantine
        from factory.fidelity.identity import FidelityRefused
        try:
            if e0quarantine.manifest_version(repo_root, task_id) ==                     e0quarantine.V2_MANIFEST:
                e0quarantine.refuse_e0(
                    "ADOPT",
                    "task %r claims integration_status 'integrated'; that "
                    "claim cannot stand in for a disposition" % task_id)
        except FidelityRefused as exc:
            row["verdict"] = HOLD
            row["reasons"].append(str(exc))
            return row
        row["verdict"] = ACCEPT
        row["reasons"].append("already integrated; nothing to collect")
        return row

    state = broker.read_state(m, repo_root)
    if state is None:
        row["reasons"].append("no broker state; this lane was never prepared")
        return row
    completion = state.get("completion") or {}
    row["completion_commit"] = completion.get("commit") \
        or m.get("completion_commit")
    if state.get("status") in ("prepared", "preparing", "running") \
            and not row["completion_commit"]:
        row["reasons"].append(f"broker state is {state.get('status')!r} and "
                              "no completion commit; still in flight")
        return row
    if state.get("status") == "failed":
        row["verdict"] = REJECT
        row["reasons"].append("broker recorded this lane FAILED")
        return row
    if not row["completion_commit"]:
        row["reasons"].append(f"broker state {state.get('status')!r} with no "
                              "completion commit; nothing to verify")
        return row

    # THE REAL DIFF, not the lane's account of it.
    try:
        row["scope_violations"] = af.diff_scope_violations(
            {**m, "completion_commit": row["completion_commit"]}, repo_root)
    except af.TaskManifestError as exc:
        row["reasons"].append(f"diff unanswerable: {exc}")
        return row                       # an unanswerable diff is not a clean one

    for rel in m.get("required_outputs") or []:
        if not (Path(repo_root) / rel).is_file():
            row["missing_outputs"].append(rel)

    report = laneresult.classify(m, repo_root)
    row["conformance"] = report["conformance"]
    row["outcome"] = report["outcome"]

    if row["scope_violations"]:
        row["verdict"] = REJECT
        row["reasons"].append(
            f"wrote outside owned_paths: {', '.join(row['scope_violations'][:8])}")
        return row
    if row["missing_outputs"]:
        row["verdict"] = PARTIAL
        row["reasons"].append(
            f"required output(s) absent: {', '.join(row['missing_outputs'])}")
        return row
    if row["outcome"] == "DELIVERED":
        # DELIVERED IS THE LANE'S OWN WORD FOR ITSELF. Where the lane
        # filed an af-lane-result/2 evidence chain, the answer comes from
        # the shared validator instead -- so a receipt whose certificate
        # does not authorise adoption cannot be accepted here on the
        # strength of the word alone.
        adoptable, why = _disposition_allows_adoption(task_id, repo_root)
        if adoptable is False:
            row["verdict"] = HOLD
            row["reasons"].append(
                "the lane reported DELIVERED and its own evidence does not "
                "support adoption: %s" % why)
            return row
        row["verdict"] = ACCEPT
        row["reasons"].append("DELIVERED, in scope, outputs present"
                              + ("; %s" % why if why else ""))
    elif row["outcome"] in ("PARTIAL", None):
        row["verdict"] = PARTIAL
        row["reasons"].append(f"lane reported {row['outcome']!r}")
    elif row["outcome"] in ("BLOCKED", "REFUSED"):
        row["verdict"] = PARTIAL
        row["reasons"].append(f"lane reported {row['outcome']!r}; the brief "
                              "was not delivered and the reason is recorded")
    else:
        row["verdict"] = HOLD
        row["reasons"].append(f"unreadable outcome {row['outcome']!r} "
                              f"({row['conformance']}); the Lead reads this "
                              "one by hand")
    return row


def _disposition_allows_adoption(task_id, repo_root):
    """(True/False/None, why). None means "this lane filed no chain".

    None is deliberately distinct from True: it says nothing was
    validated, and the caller keeps its legacy reading and records that
    it did. Collapsing the two would turn "nobody checked" into "checked
    and fine", which is the conflation this whole tranche exists to stop.
    """
    from factory.fidelity import collectability as _collect
    from factory.fidelity.identity import FidelityRefused

    root = Path(repo_root)
    namespace = root / "builds" / "_agents" / task_id

    def _read(basename):
        try:
            return json.loads((namespace / basename).read_text(
                encoding="utf-8"))
        except (OSError, ValueError):
            return None

    result = _read("result.json")
    if not isinstance(result, dict) or \
            result.get("schema_version") != _collect.V2_SCHEMA_VERSION:
        return None, ""
    try:
        disposition = _collect.validate_evidence_binding(
            _read("certificate.json"), _read("receipt.json"), result,
            _collect.read_receipt_anchor(_read("task.state.json") or {}),
            manifest={"task_id": task_id,
                      "output_namespace": "builds/_agents/%s/" % task_id},
            repo_root=root)
        _collect.assert_adoptable(disposition, what="accept")
    except FidelityRefused as exc:
        return False, str(exc)
    return True, "evidence chain validated: %s" % disposition.why


#: verify_task verdict -> the plan state it produces. A verdict this
#: module cannot reach (HOLD) leaves the task VERIFYING, which is the
#: honest state for "a human has not looked yet".
_VERDICT_STATE = {ACCEPT: "ACCEPTED", PARTIAL: "PARTIAL",
                  REJECT: "REJECTED", SUPERSEDED: "SUPERSEDED",
                  HOLD: "VERIFYING"}


def collect(plan_doc: dict, repo_root: Path = REPO_ROOT) -> dict:
    """Verify every VERIFYING task and fold the verdicts into the plan.

    Returns `{"plan": <new plan>, "verdicts": [...]}`. Locks are released
    implicitly: a task that leaves `IN_FLIGHT_STATES` stops holding
    anything, and the very next `frontier` call sees the free lock.
    """
    out = json.loads(json.dumps(plan_doc))
    verdicts = []
    for t in out["tasks"]:
        if t["state"] != "VERIFYING":
            continue
        row = verify_task(t["task_id"], repo_root)
        verdicts.append(row)
        t["state"] = _VERDICT_STATE.get(row["verdict"], "VERIFYING")
    return {"plan": out, "verdicts": verdicts}


# ---------------------------------------------------------------------------
# Provider outcomes — read the logs the workers already wrote
# ---------------------------------------------------------------------------

def _fleet_paths(repo_root: Path) -> tuple[Path, Path]:
    """Where the circuit and the ingest ledger live, FOR THIS repo root.

    Derived from the argument, never from module-level `REPO_ROOT`. The first
    version hardcoded the real repo and the evidence barrier caught it: a test
    passing a `tmp_path` root, or an ops run on an alternate root, would still
    have written into the live `builds/` tree — the same absolute-path mistake
    that made a `package_digest` checkout-dependent.
    """
    fleet = Path(repo_root) / "builds" / "_agents" / "_fleet"
    return fleet / "provider-health.json", fleet / "ingested-runs.json"


def _wave_backend(wave_id: str, repo_root: Path) -> str:
    """Which backend a wave ran on. It is the LAUNCHER that decides.

    Backend never lives on the task manifest, which is why a lane can fail
    over at zero cost — proven when `z-hand-anatomy` moved to Cursor on the
    same task id, worktree and broker state after six 529s.
    """
    try:
        doc = json.loads((repo_root / "agents" / "waves"
                          / f"{wave_id}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "unknown"
    return "cursor" if "cursor" in str(doc.get("launcher", "")).lower()         else "anthropic"


def ingest_worker_logs(repo_root: Path = REPO_ROOT,
                       health: "ph.ProviderHealth | None" = None,
                       *, now: float | None = None,
                       settle_seconds: float = 30.0) -> dict:
    """Fold every FINISHED lane's own telemetry into the circuit, once.

    This is the half of the controller that closes the loop: `wave.py` records
    only an OS exit code, so without reading the stream-json a `529` and a
    genuine worker defect are indistinguishable and the scheduler would learn
    the wrong lesson from an outage.

    A run directory is ingested AT MOST ONCE. Double-counting one 529 would
    walk the circuit from DEGRADED to OPEN on a single event, which is the
    same over-reaction — arrived at by bookkeeping instead of by panic.

    A log still being appended to is skipped rather than judged: a lane with no
    result record yet is running, not broken.
    """
    health = health if health is not None else ph.ProviderHealth.load()
    now = time.time() if now is None else now
    _, ingested_path = _fleet_paths(repo_root)
    try:
        seen = set(json.loads(ingested_path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        seen = set()

    waves_root = repo_root / "builds" / "_agents" / "_waves"
    recorded, skipped = [], []
    for stdout_log in sorted(waves_root.glob("*/*/*.stdout.log")):
        run_dir = stdout_log.parent
        key = f"{run_dir.parent.name}/{run_dir.name}/{stdout_log.name}"
        if key in seen:
            continue
        try:
            if now - stdout_log.stat().st_mtime < settle_seconds:
                skipped.append(key)          # still being written to
                continue
        except OSError:
            continue

        stderr_log = stdout_log.with_name(
            stdout_log.name.replace(".stdout.log", ".stderr.log"))
        tel = wt.read_worker_telemetry(
            stdout_log, stderr_log if stderr_log.exists() else None)
        if not tel.record_found and not tel.cursor_unavailable:
            # No verdict at all. Saying nothing is correct; inventing a
            # classification here is how a killed process becomes a "defect".
            skipped.append(key)
            continue

        backend = _wave_backend(run_dir.parent.name, repo_root)
        cls = ph.classify(tel, exit_code=None if tel.is_error else 0)
        health.record(backend, cls,
                      task_id=stdout_log.name.split(".")[0])
        seen.add(key)
        recorded.append({"lane": key, "backend": backend,
                         "classification": cls.value,
                         "provider_status": tel.provider_status,
                         "num_turns": tel.num_turns,
                         "useful_work": tel.useful_work_before_error})

    ingested_path.parent.mkdir(parents=True, exist_ok=True)
    ingested_path.write_text(json.dumps(sorted(seen), indent=2) + "\n",
                             encoding="utf-8", newline="\n")
    return {"recorded": recorded, "skipped": len(skipped)}


# ---------------------------------------------------------------------------
# Wave synthesis — one wave per backend, for this cycle's frontier
# ---------------------------------------------------------------------------

def _lane_label(task: dict) -> str:
    """<=16 chars, which the wave schema enforces."""
    label = f"{task.get('avatar', '')} {task['task_id']}".strip().upper()
    return label[:16] or task["task_id"][:16]


def synthesize_wave(plan_doc: dict, tasks: list[dict], backend: str,
                    run_id: str, repo_root: Path = REPO_ROOT,
                    dry_run: bool = False) -> dict:
    """Write `agents/waves/sched-<plan>-<run>-<backend>.json` and return it.

    The document conforms to `af-wave-0.1.0` exactly — that schema has
    `additionalProperties: false`, so there is no field to stamp
    "synthesized" into. The WAVE ID carries that fact instead, and this
    function refuses to write over any id that does not start with
    `sched-`.
    """
    if backend not in planmod.BACKENDS:
        raise ScheduleError(f"unknown backend {backend!r}")
    if not tasks:
        raise ScheduleError("refusing to synthesize an empty wave")
    if len(tasks) > 12:
        raise ScheduleError(
            f"{len(tasks)} lanes: af-wave-0.1.0 allows at most 12 per wave; "
            "the caller must split the frontier")

    launcher = plan_doc.get("launchers", {}).get(backend)
    if not launcher:
        raise ScheduleError(
            f"the plan declares no launcher for backend {backend!r}; a "
            "scheduler may not guess an executable path")

    wave_id = f"{SYNTHESIZED_PREFIX}{plan_doc['plan_id']}-{run_id}-{backend}"
    doc = {
        "schema_version": W.WAVE_SCHEMA_VERSION,
        "wave_id": wave_id,
        "milestone": plan_doc.get("milestone", "AF-SCHEDULE"),
        "project_id": plan_doc.get("project_id", "vrchat-avatar-factory"),
        "launcher": launcher,
        "prompt_template": plan_doc.get(
            "prompt_template", "agents/waves/worker-prompt.template.md"),
        "smoke_prompt_template": plan_doc.get(
            "smoke_prompt_template", "agents/waves/smoke-prompt.template.md"),
        "protocol_doc": plan_doc.get("protocol_doc",
                                     "docs/p0/WORKER-PROTOCOL-P0.md"),
        "handshake_watch_seconds": int(plan_doc.get("handshake_watch_seconds",
                                                    180)),
        "smoke_handshake_watch_seconds": 20,
        "stagger_seconds": float(plan_doc.get("stagger_seconds", 4)),
        "board_refresh_seconds": float(plan_doc.get("board_refresh_seconds",
                                                    10)),
        "lanes": [{"task_id": t["task_id"], "label": _lane_label(t)}
                  for t in tasks],
        "notes": (f"Synthesized by tools/af/schedule.py for plan "
                  f"{plan_doc['plan_id']} run {run_id}. Not hand-authored: "
                  f"this is one cycle's computed frontier for the "
                  f"{backend} backend. Launched with wait=False, so no lane "
                  f"in it waits on any other."),
    }
    for t in tasks:
        brief = t.get("brief")
        if brief and (Path(repo_root) / brief).is_file():
            for lane in doc["lanes"]:
                if lane["task_id"] == t["task_id"]:
                    lane["brief"] = brief

    path = W.waves_dir(repo_root) / f"{wave_id}.json"
    if path.exists() and not path.name.startswith(SYNTHESIZED_PREFIX):
        raise ScheduleError(f"refusing to overwrite {path}: not a "
                            "synthesized wave")
    if not dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    return {"wave_id": wave_id, "path": str(path), "doc": doc,
            "written": not dry_run}


# ---------------------------------------------------------------------------
# fleet.json — the answer to "why is that slot idle?"
# ---------------------------------------------------------------------------

def fleet_rows(plan_doc: dict, result: dict, probe: dict,
               launched: list[dict] | None = None) -> list[dict]:
    launched_by_task = {row["task_id"]: row for row in (launched or [])}
    live = {row["task_id"]: row
            for row in (probe.get("workers") or {}).get("tasks") or []}
    blocked = {row["task_id"]: row for row in result["not_chosen"]}

    rows = []
    for t in plan_doc.get("tasks") or []:
        tid = t["task_id"]
        spawn = launched_by_task.get(tid) or {}
        worker = live.get(tid) or {}
        rows.append({
            "worker": spawn.get("pid") or worker.get("pid"),
            "backend": t.get("backend"),
            "avatar": t.get("avatar"),
            "task": tid,
            "priority": t.get("priority"),
            "resource_class": (t.get("resource_profile") or {}).get("class"),
            "locks": (t.get("resource_profile") or {}).get("locks") or [],
            "worktree": spawn.get("worktree") or worker.get("worktree_path"),
            "status": t.get("state"),
            "started": spawn.get("started_utc"),
            "last_activity": worker.get("seen_utc"),
            "exit_code": spawn.get("exit"),
            "blocked_reason": (blocked.get(tid) or {}).get("reason"),
            "blocked_detail": (blocked.get(tid) or {}).get("detail"),
        })
    return sorted(rows, key=lambda r: (str(r["priority"]), str(r["task"])))


def write_fleet(payload: dict, repo_root: Path = REPO_ROOT) -> Path:
    path = Path(repo_root) / FLEET_NAMESPACE / FLEET_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True,
                              default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


# ---------------------------------------------------------------------------
# One cycle
# ---------------------------------------------------------------------------

def cycle(plan_id: str, repo_root: Path = REPO_ROOT, *,
          dry_run: bool = False, max_workers: int = DEFAULT_MAX_WORKERS,
          backends: dict | None = None, run_id: str | None = None,
          probe: dict | None = None, do_launch: bool = True,
          provider_health: "ph.ProviderHealth | None" = None) -> dict:
    """probe -> reconcile -> collect -> frontier -> prepare -> launch.

    Safe to call at any moment, including the instant a worker exits.
    Reconciliation happens FIRST and from evidence, so an extra call
    never relaunches a lane that has already run.
    """
    run_id = run_id or W.new_run_id()
    probe = cap.probe(repo_root) if probe is None else probe

    # The controller is consulted BEFORE launching and told every outcome
    # AFTER. Both halves are needed: without the consult, N lanes each get an
    # independent retry decision inside one outage; without the ingest, the
    # circuit never learns that the outage happened at all.
    health_path, _ = _fleet_paths(repo_root)
    health = (ph.ProviderHealth.load(health_path)
              if provider_health is None else provider_health)
    # A DRY CYCLE WRITES NOTHING. The ingest ledger is a write, so a dry run
    # that ingested would mark run dirs consumed without ever acting on them —
    # and the next real cycle would then skip the outage it needed to see.
    ingested = ({"recorded": [], "skipped": 0} if dry_run
                else ingest_worker_logs(repo_root, health))

    doc = planmod.load_plan(plan_id, repo_root)
    reconciled = planmod.reconcile(doc, repo_root)
    collected = collect(reconciled, repo_root)
    current = collected["plan"]

    caps = budget(probe, current, max_workers=max_workers, backends=backends)
    result = planmod.frontier(current, caps)

    audit = {
        "no_silent_idle": planmod.no_silent_idle(current, caps, result),
        "reason_completeness": planmod.reasons_are_complete(current, result),
    }

    waves: list[dict] = []
    launched: list[dict] = []
    problems: list[str] = []
    holds: list[dict] = []

    by_backend: dict[str, list[dict]] = {}
    for t in result["chosen_tasks"]:
        by_backend.setdefault(t["backend"], []).append(t)

    for backend, tasks in sorted(by_backend.items()):
        allowed, why = health.may_launch(backend)
        if not allowed and not dry_run:
            # A held backend is NOT a Factory problem and must never land in
            # `problems`, because that would set ok=False and report a
            # provider's outage as our defect. It is an explained idle slot,
            # which is the whole difference this patch exists to make.
            holds.append({"backend": backend, "reason": why,
                          "lanes": [t["task_id"] for t in tasks]})
            continue
        ramp = health.concurrency_cap(backend)
        if ramp is not None and len(tasks) > ramp:
            # RECOVERING: exactly one canary, then 1 -> 2 -> 4. The lanes not
            # taken this cycle are not lost; the next cycle re-chooses them.
            holds.append({"backend": backend,
                          "reason": (f"BACKEND_UNAVAILABLE: {backend} is "
                                     f"RECOVERING, ramp allows {ramp}"),
                          "lanes": [t["task_id"] for t in tasks[ramp:]]})
            tasks = tasks[:ramp]
        try:
            synth = synthesize_wave(current, tasks, backend, run_id,
                                    repo_root, dry_run=dry_run)
        except ScheduleError as exc:
            problems.append(f"{backend}: {exc}")
            continue
        waves.append({"backend": backend, "wave_id": synth["wave_id"],
                      "path": synth["path"], "written": synth["written"],
                      "lanes": [t["task_id"] for t in tasks]})
        if dry_run or not do_launch:
            continue
        try:
            prep = W.prepare_wave(synth["wave_id"], repo_root)
            if not prep["ok"]:
                problems.append(
                    f"{synth['wave_id']}: prepare refused: "
                    + "; ".join(prep["problems"]
                                + [f"{r['task_id']}: {p}" for r in prep["lanes"]
                                   for p in r["problems"]]))
                continue
            # THE FLAG THAT REMOVES THE BARRIER.
            run = W.launch(synth["wave_id"], repo_root, board=False,
                           wait=False)
            waves[-1]["run_id"] = run["run_id"]
            waves[-1]["ok"] = run["ok"]
            launched += [{"task_id": w["task_id"], "pid": w["pid"],
                          "worktree": w["worktree"],
                          "started_utc": w["started_utc"],
                          "exit": w["exit"], "wave_id": synth["wave_id"]}
                         for w in run["workers"]]
            if not run["ok"]:
                problems.append(f"{synth['wave_id']}: launch reported not ok")
        except (W.WaveError, broker.BrokerError, af.TaskManifestError,
                OSError) as exc:
            problems.append(f"{synth['wave_id']}: {exc}")

    for row in launched:
        task = planmod.task_by_id(current, row["task_id"])
        if task is not None:
            task["state"] = "RUNNING"

    payload = {
        "utc": _utc(),
        "plan_id": plan_id,
        "run_id": run_id,
        "dry_run": bool(dry_run),
        "capacity": caps,
        "measured": {"ram": probe.get("ram"), "vram": probe.get("vram"),
                     "cpu": probe.get("cpu"),
                     "processes": probe.get("processes"),
                     "workers_live": (probe.get("workers") or {}).get("live")},
        "transitions": reconciled.get("transitions", []),
        "verdicts": collected["verdicts"],
        "frontier": {k: v for k, v in result.items() if k != "chosen_tasks"},
        "termination": planmod.termination(current),
        "audit": audit,
        "waves": waves,
        "launched": launched,
        "problems": problems,
        "holds": holds,
        "provider_health": health.to_dict(),
        "provider_ingested": ingested,
        "states": planmod.summarise(current),
        "fleet": fleet_rows(current, result, probe, launched),
        "ok": not problems and not audit["no_silent_idle"]
        and not audit["reason_completeness"],
    }
    if not dry_run:
        payload["fleet_path"] = str(write_fleet(payload, repo_root))
        health.save(health_path)
    return payload


def run(plan_id: str, repo_root: Path = REPO_ROOT, *,
        interval: int = DEFAULT_INTERVAL, max_cycles: int = 0,
        dry_run: bool = False, max_workers: int = DEFAULT_MAX_WORKERS,
        backends: dict | None = None, sleep=time.sleep, wait_deadline_cycles: int = 720) -> dict:
    """Cycle until the plan is complete, needs a human, or needs a Lead decision.

    The stop decision comes from `plan.termination` on the ACTUAL task states and the transitive dependency graph, never from "nothing chosen this cycle":
    a task waiting for a lock, a worker slot or a backend (RESOURCE_BLOCKED / BACKEND_UNAVAILABLE), or blocked behind such a task, is WORKING and the loop keeps
    cycling.  That wait is bounded by `wait_deadline_cycles` consecutive cycles with no task in flight and none chosen (stopped_because = wait_deadline, never completion).
    BLOCKED_DEPENDENCY and NO_SAFE_WORK are not boundaries.  Spinning on a human boundary would burn a machine to look busy, so a plan whose every remaining task ends at Gary stops.
    """
    cycles = []
    n = 0
    idle_waits = 0
    stopped = None
    while True:
        n += 1
        payload = cycle(plan_id, repo_root, dry_run=dry_run,
                        max_workers=max_workers, backends=backends)
        cycles.append(payload)
        if payload["problems"]:
            stopped = "problems"
            break
        term = payload["termination"]["state"]
        if term == planmod.PLAN_COMPLETE:
            stopped = "plan_complete"
            break
        if term == planmod.HUMAN_ONLY:
            stopped = "human_boundary"
            break
        if term == planmod.LEAD_NEEDED:
            stopped = "lead_decision_needed"
            break
        fr = payload["frontier"]
        idle_waits = idle_waits + 1 if (not fr["chosen"] and not fr["in_flight"]) else 0
        if idle_waits >= wait_deadline_cycles:
            stopped = "wait_deadline"
            break
        if max_cycles and n >= max_cycles:
            stopped = "max_cycles"
            break
        sleep(interval)
    return {"plan_id": plan_id, "cycles": len(cycles), "stopped_because": stopped, "last": cycles[-1]}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _print_cycle(payload: dict) -> None:
    fr = payload["frontier"]
    print(f"\naf-schedule {payload['plan_id']} run {payload['run_id']}"
          f"{' [DRY RUN]' if payload['dry_run'] else ''}")
    ram = payload["measured"]["ram"] or {}
    vram = payload["measured"]["vram"] or {}
    print(f"  RAM  {ram.get('free_mb')} MB free ({ram.get('source')})")
    print(f"  VRAM {vram.get('free_mib')} MiB free ({vram.get('source')})")
    print(f"  slots {fr['slots']['live_workers']}/"
          f"{fr['slots']['worker_slots']} used, "
          f"heavy {fr['slots']['live_heavy']}/{fr['slots']['heavy_slots']}")
    print("\n  RUN:")
    for tid in fr["chosen"] or ["    (nothing)"]:
        print(f"    {tid}")
    if fr["in_flight"]:
        print("\n  IN FLIGHT:")
        for tid in fr["in_flight"]:
            print(f"    {tid}")
    if fr["not_chosen"]:
        print("\n  DEFER:")
        for row in fr["not_chosen"]:
            print(f"    {row['task_id']:<28} {row['reason']}")
            print(f"      {row['detail']}")
    for row in payload["verdicts"]:
        print(f"\n  COLLECTED {row['task_id']}: {row['verdict']}"
              f" — {'; '.join(row['reasons'])}")
    if payload["audit"]["no_silent_idle"]:
        print("\n  ORCHESTRATOR DEFECT — capacity idle with safe ready work:")
        for v in payload["audit"]["no_silent_idle"]:
            print(f"    {v['task_id']}: {v['what']}")
    for p in payload["problems"]:
        print(f"\n  PROBLEM: {p}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="af-schedule")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    sub = parser.add_subparsers(dest="command")
    for name in ("cycle", "run"):
        p = sub.add_parser(name)
        p.add_argument("plan_id")
        p.add_argument("--dry-run", action="store_true")
        p.add_argument("--json", action="store_true")
        p.add_argument("--max-workers", type=int,
                       default=DEFAULT_MAX_WORKERS)
        p.add_argument("--no-cursor", action="store_true",
                       help="claude backend only this cycle")
        p.add_argument("--no-claude", action="store_true")
        if name == "run":
            p.add_argument("--interval", type=int, default=DEFAULT_INTERVAL)
            p.add_argument("--max-cycles", type=int, default=0)
    p_plan = sub.add_parser("plan")
    p_plan.add_argument("plan_id")
    p_plan.add_argument("--json", action="store_true")
    sub.add_parser("capacity")

    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.command is None:
        parser.print_help()
        return 2
    root = args.repo_root

    try:
        if args.command == "capacity":
            print(json.dumps(cap.probe(root), indent=2, sort_keys=True,
                             default=str))
            return 0
        if args.command == "plan":
            doc = planmod.load_plan(args.plan_id, root)
            problems = planmod.validate_plan(doc)
            reconciled = planmod.reconcile(doc, root) if not problems else None
            report = {"plan_id": args.plan_id, "problems": problems,
                      "states": planmod.summarise(reconciled or doc),
                      "transitions": (reconciled or {}).get("transitions", [])}
            print(json.dumps(report, indent=2, sort_keys=True, default=str))
            return 1 if problems else 0
        backends = {"claude": not args.no_claude,
                    "cursor": not args.no_cursor}
        if args.command == "cycle":
            payload = cycle(args.plan_id, root, dry_run=args.dry_run,
                            max_workers=args.max_workers, backends=backends)
            if args.json:
                print(json.dumps(payload, indent=2, sort_keys=True,
                                 default=str))
            else:
                _print_cycle(payload)
            return 0 if payload["ok"] else 1
        if args.command == "run":
            report = run(args.plan_id, root, interval=args.interval,
                         max_cycles=args.max_cycles, dry_run=args.dry_run,
                         max_workers=args.max_workers, backends=backends)
            if args.json:
                print(json.dumps(report, indent=2, sort_keys=True,
                                 default=str))
            else:
                _print_cycle(report["last"])
                print(f"\n  stopped: {report['stopped_because']} after "
                      f"{report['cycles']} cycle(s)")
            return 0 if report["last"]["ok"] else 1
    except (ScheduleError, planmod.PlanError, W.WaveError,
            broker.BrokerError, af.TaskManifestError) as exc:
        print(f"af-schedule: {exc}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
