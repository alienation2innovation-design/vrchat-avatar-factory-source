"""Fast loop / full certification split, shared CLI controls, and the iteration driver.

    add_iteration_args(parser); mode = resolve_mode(args)     # ModeError -> exit 2
    result = run_iteration(adapter, mode, repo_root=..., product=..., stage=..., inputs={...})

HARD RULE: nothing here yields a production candidate or a PASS certificate unless
`--full-certification` is given. Without it every run is a FAST loop: output goes
to builds/_dev/<product>/<stage>/<UTC>/, carries FAST_LOOP.json, and every report
field says status FAST_LOOP_NOT_CERTIFIABLE. `--full-certification` forbids
--side != both, --only, --resume, --no-export, --no-captures.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from factory.iterate import FAST_MARKER, FAST_STATUS
from factory.iterate import failures as F
from factory.iterate import guard
from factory.iterate.profile import StageProfile


class ModeError(Exception):
    """Contradictory or unsafe iteration flags (CLI exit 2)."""


@dataclass
class IterationMode:
    full_certification: bool = False
    sides: tuple = ("left", "right")
    only: tuple = ()
    resume: str | None = None
    export: bool = False
    captures: bool = False
    diagnostic_preview: bool = False

    @property
    def kind(self) -> str:
        return "FULL" if self.full_certification else "FAST"

    @property
    def certifiable(self) -> bool:
        return self.full_certification


def add_iteration_args(p) -> None:
    g = p.add_argument_group("iteration (fast loop unless --full-certification)")
    g.add_argument("--side", choices=("left", "right", "both"), default=None, help="affected side only (fast loop); default both")
    g.add_argument("--only", action="append", default=[], metavar="GATE_OR_REGION", help="run only this gate/region (repeatable; fast loop only)")
    g.add_argument("--resume", metavar="DEV_OUTPUT", help="resume from a development output under builds/_dev (fast loop only)")
    g.add_argument("--no-export", action="store_true", help="never write GLB/NPZ exports")
    g.add_argument("--no-captures", action="store_true", help="never write captures/renders")
    g.add_argument("--fast-export", action="store_true", help="fast loop: explicitly request a (diagnostic) export")
    g.add_argument("--fast-captures", action="store_true", help="fast loop: explicitly request captures")
    g.add_argument("--diagnostic-preview", action="store_true", help="publish a DIAGNOSTIC 'FAST LOOP' live preview")
    g.add_argument("--full-certification", action="store_true",
                   help="both sides, every gate, exact export, hashes, captures, immutable evidence; the ONLY mode that can certify")


def resolve_mode(args) -> IterationMode:
    side = getattr(args, "side", None)
    only = tuple(getattr(args, "only", None) or ())
    resume = getattr(args, "resume", None)
    no_export, no_cap = bool(getattr(args, "no_export", False)), bool(getattr(args, "no_captures", False))
    full = bool(getattr(args, "full_certification", False))
    if full:
        bad = [n for n, v in (("--side " + str(side), side not in (None, "both")), ("--only", bool(only)), ("--resume", bool(resume)),
                              ("--no-export", no_export), ("--no-captures", no_cap)) if v]
        if bad:
            raise ModeError("--full-certification cannot be combined with " + ", ".join(bad) +
                            ": a certification covers both sides, every gate, the exact export and all captures")
        return IterationMode(True, ("left", "right"), (), None, True, True, bool(getattr(args, "diagnostic_preview", False)))
    if resume:
        if not guard._under_dev(str(resume)):
            raise ModeError("--resume must name a development output under builds/_dev (never a production or _work output)")
    if getattr(args, "fast_export", False) and no_export:
        raise ModeError("--fast-export contradicts --no-export")
    if getattr(args, "fast_captures", False) and no_cap:
        raise ModeError("--fast-captures contradicts --no-captures")
    sides = ("left", "right") if side in (None, "both") else (side,)
    return IterationMode(False, sides, only, resume, bool(getattr(args, "fast_export", False)) and not no_export,
                         bool(getattr(args, "fast_captures", False)) and not no_cap, bool(getattr(args, "diagnostic_preview", False)))


# ----------------------------------------------------------------- fast outputs

def fast_output_dir(repo_root, product: str, stage: str, now=None) -> Path:
    stamp = now or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return Path(repo_root) / "builds" / "_dev" / product / stage / stamp


def write_fast_marker(out_dir, *, reason: str, inputs: dict, mode: IterationMode | None = None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    doc = {"fast_loop": True, "certifiable": False, "status": FAST_STATUS, "reason": reason, "inputs": inputs,
           "mode": {"sides": list(mode.sides), "only": list(mode.only), "resume": mode.resume} if mode else None}
    if mode is not None and set(mode.sides) != {"left", "right"}:                 # a one-side run is a REGION_ONLY focused diagnostic (see factory.qa.eye_author.derive_result_kind)
        doc.update(region_only=True, authored_sides=list(mode.sides))
    p = out / FAST_MARKER
    p.write_text(json.dumps(doc, indent=2, sort_keys=True), "utf-8")
    return p


def update_fast_marker(out_dir, **fields) -> Path:
    """Add fields (e.g. result_kind) to an existing FAST_LOOP.json; `certifiable` can never be set true here."""
    p = Path(out_dir) / FAST_MARKER
    doc = json.loads(p.read_text("utf-8"))
    doc.update(fields)
    doc["certifiable"] = False
    p.write_text(json.dumps(doc, indent=2, sort_keys=True), "utf-8")
    return p


def stamp_fast(report: dict) -> dict:
    """Every report/receipt field of a fast run says FAST_LOOP_NOT_CERTIFIABLE (also in nested verdict fields)."""
    r = dict(report)
    for k in ("status", "result", "verdict", "overall"):
        if k in r:
            r[k] = FAST_STATUS
    r.update(status=FAST_STATUS, fast_loop=True, certifiable=False)
    return r


@dataclass
class Context:
    repo_root: Path
    product: str
    stage: str
    mode: IterationMode
    out_dir: Path
    inputs: dict
    prof: StageProfile
    state_path: Path


class StageAdapter(Protocol):
    def run_fast(self, ctx: Context) -> dict: ...
    def run_full(self, ctx: Context) -> dict: ...
    def extract_failures(self, report: dict) -> list: ...
    def fixture_inputs(self, report: dict, records: list) -> dict: ...


@dataclass
class IterationResult:
    exit_code: int                  # 0 ok, 1 failed, 2 refused/usage
    kind: str
    out_dir: Path | None
    report: dict | None = None
    routing: dict | None = None
    message: str = ""


def run_iteration(adapter, mode: IterationMode, *, repo_root, product: str, stage: str, inputs: dict,
                  full_out_dir=None, now=None) -> IterationResult:
    repo_root = Path(repo_root)
    sp = F.state_path(repo_root, product, stage)
    prof = StageProfile(product, stage, mode.kind)
    if mode.full_certification:
        try:
            F.check_full_allowed(sp)
        except F.FullRunRefused as exc:
            return IterationResult(2, "FULL", None, message=f"REFUSED: {exc}")
        out = Path(full_out_dir) if full_out_dir else repo_root / "builds" / "_work" / product / f"{stage}-{now or time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
        out.mkdir(parents=True, exist_ok=True)
        ctx = Context(repo_root, product, stage, mode, out, inputs, prof, sp)
        report = adapter.run_full(ctx)
        passed = str(report.get("status")) == "PASS"
        routing = None
        if passed:
            F.record_full_pass(sp)
        else:
            recs = adapter.extract_failures(report)
            fi = adapter.fixture_inputs(report, recs) if recs else {}
            if recs:
                with prof.phase("failure_routing"):
                    routing = F.route_failure(repo_root=repo_root, product=product, stage=stage,
                                              out_dir=repo_root / "builds" / "_dev" / product / stage / f"failure-{out.name}",
                                              records=recs, **fi)
        prof.write(out)
        return IterationResult(0 if passed else 1, "FULL", out, report, routing)
    out = fast_output_dir(repo_root, product, stage, now)
    out.mkdir(parents=True, exist_ok=True)
    ctx = Context(repo_root, product, stage, mode, out, inputs, prof, sp)
    write_fast_marker(out, reason="fast loop: affected side/region only, focused gates, diagnostic output; not a certification",
                      inputs=inputs, mode=mode)
    report = stamp_fast(adapter.run_fast(ctx))
    (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True, default=str), "utf-8")
    st = F.load_state(sp)
    prof.notes["breaker_tripped"] = bool(st["breaker"]["tripped"])
    prof.write(out)
    return IterationResult(0, "FAST", out, report, None)
