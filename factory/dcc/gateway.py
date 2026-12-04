"""The typed DCC gateway: nine operations, each a route into a module
that already exists.

    capabilities  read-only probe of every pinned tool; starts nothing
    prepare       open an attempt: adapter.prepare, or the Wrap/ZBrush
                  operator-packet writers for an INTERACTIVE pin
    attempt       run a prepared attempt's bound plan: adapter.invoke
    seal          adapter.seal (an invocation's return) or
                  attempts.seal_return (an operator's return)
    render        boards.render_matched_boards: the FACTORY renders
                  matched input/candidate review boards for an
                  invocation attempt, bound by digest; host-side
    verify        adapter.verify and/or the capability's own verifier
    compare       two sealed returns, by digest; read-only
    ingest        ingest.authorize_ingest, then hand the authorization
                  to a caller-supplied launcher; never Blender itself
    status        what an attempt directory contains, derived from disk

THIS IS THE WHOLE TABLE, and a test asserts nothing else is public. An
MCP facade or an agent handed this module can orchestrate external
tools through typed operations and cannot obtain an execution channel
from it: there is no `run`, `execute`, `shell`, `python` or `eval`; no
`install`, `login`, `purchase` or `accept_terms`, because the probe and
the adapter already refuse each of those and a gateway that offered
them would be undoing that; no `save_blend`, because the only Blender
writer in this capability is `blender_scripts/authoring/dcc_ingest.py`
under the capacity-one lease and this module does not launch it; and no
`promote`, `publish`, `approve` or `shown`, because visual approval,
promotion, publishing and a human test are four separate human
decisions that nothing here may record. Every result says so in
`what_this_is_not`.

ONE STATE MODEL. An attempt directory, opened by `attempts.create_attempt`
and sealed by `attempts.seal_return`, with the adapter's plan and
receipt under `adapter/` and the tool's output under `work/`. This
module adds no store, no lock, no lease and no second layout; `status`
DERIVES its answer from what is on disk rather than reading a state
field, because the attempt record's own `state` is written once and
the seal is the presence of `return.json`.

PATH CONTAINMENT. Every path argument goes through
`factory.dcc.invocation.contained`, which is `factory.dcc.exchange.contained`
plus the junction/symlink walk: the RESOLVED path must sit under the
repository root, and a lexical path that resolves elsewhere names the
reparse point it crossed and refuses without following it.

Host-side only: nothing here imports the Blender Python module, opens
or writes a `.blend`, launches a process, or takes the writer lease.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from factory import techreg
from factory.dcc import adapter
from factory.dcc import attempts as attempts_mod
from factory.dcc import boards as boards_mod
from factory.dcc import capabilities as caps
from factory.dcc import ingest as ingest_mod
from factory.dcc import invocation as inv
from factory.dcc import wrap, zbrush
from factory.dcc.adapters import autoremesher, meshoptimizer
from factory.dcc.attempts import AttemptRecord
from factory.dcc.capabilities import ToolPin
from factory.dcc.exchange import (repo_relative, sha256_file,
                                  write_json_exclusive)
from factory.dcc.ingest import IngestAuthorization, LiveState
from factory.dcc.model import DccContractError, TopologyMode

#: The whole table. `OPERATION_TABLE` at the bottom binds each name to
#: its function, and a test asserts the two agree and that no other
#: public function exists in this module.
OPERATIONS = ("capabilities", "prepare", "attempt", "render", "seal",
              "verify", "compare", "ingest", "status")

#: The one Blender-side importer. The gateway names it for the launcher
#: and never runs it: it is the caller's launcher, under the existing
#: lease, that starts Blender.
IMPORTER = (Path(__file__).resolve().parents[2] / "blender_scripts"
            / "authoring" / "dcc_ingest.py")

#: Capabilities whose `prepare` writes an operator packet rather than
#: binding an unattended plan. Both are INTERACTIVE tools; both packet
#: writers open the attempt through `attempts.create_attempt`.
PACKET_WRITERS: dict[str, str] = {
    wrap.CAPABILITY: "wrap.prepare_wrap_attempt",
    zbrush.CAPABILITY: "zbrush.prepare_zbrush_attempt",
}

#: Capability-specific verifiers `verify` routes to by the attempt's
#: capability, beside `adapter.verify`. Each takes (repo_root,
#: attempt_root) and NOTHING from the caller: what an AutoRemesher
#: return is judged against was derived from its input and pinned in
#: the attempt at prepare time, and the route reads it back.
#: Resolved by attribute AT CALL TIME (module, attribute name), so the
#: table names the function rather than capturing it.
CAPABILITY_VERIFIERS: dict[str, tuple[str, Any, str]] = {
    wrap.CAPABILITY: ("wrap.verify_wrap_return", wrap, "verify_wrap_return"),
    zbrush.CAPABILITY: ("zbrush.verify_zbrush_return", zbrush,
                        "verify_zbrush_return"),
    autoremesher.CAPABILITY: ("adapters.autoremesher.verify_from_attempt",
                              autoremesher, "verify_from_attempt"),
    meshoptimizer.CAPABILITY: ("adapters.meshoptimizer.verify_from_attempt",
                               meshoptimizer, "verify_from_attempt"),
}

#: The sub-directory of an attempt where an ingest's authorization and
#: the importer's receipt land, keyed by the caller's ingest id.
INGEST_DIRECTORY = "ingest"
AUTHORIZATION_NAME = "authorization.json"
INGEST_RECEIPT_NAME = "ingest-receipt.json"

#: Derived attempt phases, in order. `status` reports the LAST one whose
#: evidence is on disk.
OPEN, PREPARED, INVOKED, SEALED = "OPEN", "PREPARED", "INVOKED", "SEALED"

WHAT_THIS_IS_NOT = (
    "a visual approval, a promotion, a publishing step or a human-test "
    "claim. Gary judges appearance by looking; promotion and publishing "
    "are separate human decisions; a headset test runs through its own "
    "gate. This operation records none of those and cannot")


class GatewayRefused(DccContractError):
    """A refusal the gateway makes before reaching a shared module.

    A subclass of `DccContractError` so a caller catching the contract's
    refusals catches these too; distinct so a report can say which
    layer refused.
    """


# --------------------------------------------------------------- values


@dataclass(frozen=True)
class InvocationSpec:
    """What `prepare` needs to bind an unattended plan. See
    `adapter.prepare`; the fields are its keyword arguments. There is
    no executable digest here on purpose: the declared identity is the
    pin's `exe_sha256`, and a spec field for it would let the caller
    override the pin."""

    argv: Iterable[str] | Callable[[AttemptRecord], Iterable[str]]
    outputs: Mapping[str, str]
    inputs: Iterable[str] = ()
    environment_allowlist: Iterable[str] = ()
    timeout_s: int | None = None


@dataclass(frozen=True)
class PacketSpec:
    """What `prepare` needs to brief a human for an INTERACTIVE tool."""

    operator: str | None = None
    defect_brief: str | None = None


@dataclass(frozen=True)
class IngestRequest:
    """Everything a launcher needs to run the importer under the lease.

    The gateway builds this and hands it over. It contains PATHS to the
    source and output `.blend`; the gateway has opened neither.
    """

    repo_root: Path
    importer: Path
    authorization_path: Path
    authorization: IngestAuthorization
    source_blend: Path
    output_blend: Path
    receipt_path: Path


# ------------------------------------------------------------- plumbing


def _root(repo_root) -> Path:
    return Path(repo_root).resolve()


def _contained(root: Path, candidate, what: str) -> Path:
    """`exchange.contained` plus the junction walk; see the module doc."""
    return inv.contained(root, candidate, what)


def _attempt_at(root: Path, attempt_path) -> tuple[Path, AttemptRecord]:
    attempt_root = _contained(root, attempt_path, "attempt path")
    manifest = attempt_root / attempts_mod.ATTEMPT_MANIFEST
    if not manifest.is_file():
        raise GatewayRefused(
            f"{attempt_root} is not an attempt: no "
            f"{attempts_mod.ATTEMPT_MANIFEST} in it")
    try:
        record = attempts_mod.read_attempt(root, attempt_root)
    except (OSError, ValueError, KeyError) as problem:
        raise GatewayRefused(
            f"{manifest} is not a readable attempt record: "
            f"{type(problem).__name__}: {problem}") from None
    return attempt_root, record


def _result(operation: str, *, changes_made: bool, **fields) -> dict:
    document = {"operation": operation, "changes_made": bool(changes_made),
                "what_this_is_not": WHAT_THIS_IS_NOT}
    document.update(fields)
    return document


def _rel(root: Path, path) -> str:
    return repo_relative(root, path)


def _receipt_summary(root: Path, receipt: inv.InvocationReceipt) -> dict:
    return {
        "receipt_path": _rel(root, receipt.path),
        "outcome": receipt.outcome,
        "exit_code": receipt.document.get("exit_code"),
        "is_success": inv.is_success(receipt),
        "is_failure": inv.is_failure(receipt),
        "is_operator_action": inv.is_operator_action(receipt),
        "operator_instruction": receipt.operator_instruction,
        "refusals": list(receipt.refusals),
        "artifacts": {row.role: {"path": row.path, "sha256": row.sha256,
                                 "bytes": row.bytes}
                      for row in receipt.artifacts},
    }


# --------------------------------------------------------- capabilities


def capabilities(repo_root, *,
                 pins: Mapping[str, ToolPin] | None = None,
                 config_path: str | Path | None = None,
                 registry_path: str | Path = techreg.DEFAULT_REGISTRY_PATH,
                 runner: Callable[[list[str]], Any] | None = None,
                 exists: Callable[[Path], bool] | None = None) -> dict:
    """Probe every pinned tool through `adapter.probe`. Read-only.

    With `runner=None` (the default) nothing is started and the best
    answer for an installed tool is INSTALLED_UNVERIFIED. A runner, when
    supplied, is a CALLABLE taking an argument vector; a string is a
    shell command and is refused.
    """
    root = _root(repo_root)
    if runner is not None and not callable(runner):
        raise GatewayRefused(
            f"the version reader must be a callable taking an argument "
            f"vector, not {type(runner).__name__}; the gateway never "
            f"runs a command line")
    if pins is None:
        pins = caps.load_pins(config_path or caps.DEFAULT_CONFIG_PATH)

    rows = []
    for capability in sorted(pins):
        record = adapter.probe(pins[capability], registry_path, runner,
                               exists=exists)
        observed = record.observation
        rows.append({
            "capability": observed.capability,
            "technology_id": observed.technology_id,
            "state": observed.state.value,
            "ready": record.ready,
            "mode": observed.mode,
            "use_scope": observed.use_scope,
            "required_version": observed.required_version,
            "observed_version": observed.observed_version,
            "executable_sha256": record.executable_sha256,
            "declared_sha256": record.declared_sha256,
            "identity": record.identity,
            "reasons": list(observed.reasons),
        })
    ready = [row for row in rows if row["ready"]]
    return _result(
        "capabilities", changes_made=False, repo_root=str(root),
        tools=rows, ready_count=len(ready),
        started_anything=runner is not None,
        what_this_probe_did_not_do=(
            "install anything, accept any terms, sign into anything or "
            "spend anything. A file on disk is not a verified version and "
            "an unread licence is not a clearance"))


# -------------------------------------------------------------- prepare


def prepare(repo_root, exchange_path, pin: ToolPin, *, attempt_id: str,
            invocation: InvocationSpec | None = None,
            packet: PacketSpec | None = None,
            registry_path: str | Path = techreg.DEFAULT_REGISTRY_PATH,
            runner: Callable[[list[str]], Any] | None = None) -> dict:
    """Open one attempt against a verified exchange.

    An UNATTENDED pin takes an `InvocationSpec` and routes to
    `adapter.prepare`, which verifies the exchange, opens the attempt
    and binds the plan. A pin for one of `PACKET_WRITERS` takes a
    `PacketSpec` and routes to that module's operator-packet writer,
    after `adapter.probe` reports READY -- a packet is not written for a
    tool this machine cannot vouch for. Giving both specs, or the wrong
    one, is refused before anything is opened.
    """
    root = _root(repo_root)
    if not isinstance(pin, ToolPin):
        raise GatewayRefused(
            f"prepare takes a ToolPin, not {type(pin).__name__}")
    if invocation is not None and not isinstance(invocation, InvocationSpec):
        raise GatewayRefused(
            f"`invocation` must be an InvocationSpec, not "
            f"{type(invocation).__name__}; a command line is not a plan")
    if packet is not None and not isinstance(packet, PacketSpec):
        raise GatewayRefused(
            f"`packet` must be a PacketSpec, not {type(packet).__name__}")
    if invocation is not None and packet is not None:
        raise GatewayRefused(
            "prepare takes an InvocationSpec OR a PacketSpec; an operator "
            "packet carries no argument vector and a plan briefs no human")
    manifest_path = _contained(root, exchange_path, "exchange manifest")

    route = PACKET_WRITERS.get(pin.capability)
    if route is None:
        if invocation is None:
            raise GatewayRefused(
                f"{pin.capability!r} is an unattended capability and needs "
                f"an InvocationSpec")
        plan = adapter.prepare(
            root, manifest_path, pin, attempt_id=str(attempt_id),
            argv=invocation.argv,
            environment_allowlist=invocation.environment_allowlist,
            inputs=invocation.inputs, outputs=invocation.outputs,
            timeout_s=invocation.timeout_s)
        return _result(
            "prepare", changes_made=True, route="adapter.prepare",
            capability=plan.capability, attempt_id=plan.attempt.attempt_id,
            attempt_path=_rel(root, plan.attempt.path),
            exchange_path=plan.attempt.exchange_path,
            exchange_sha256=plan.attempt.exchange_sha256,
            plan_path=_rel(root, plan.adapter_dir / inv.PLAN_NAME),
            argv=list(plan.argv),
            outputs={role: path for role, path in plan.outputs},
            timeout_s=plan.timeout_s)

    if packet is None:
        raise GatewayRefused(
            f"{pin.capability!r} is an interactive capability and needs a "
            f"PacketSpec, not an argument vector")
    if runner is not None and not callable(runner):
        raise GatewayRefused(
            "the version reader must be a callable, not a command line")
    record = adapter.probe(pin, registry_path, runner)
    if not record.ready:
        raise GatewayRefused(
            f"{pin.capability} is {record.observation.state.value}, not "
            f"READY: {'; '.join(record.observation.reasons) or 'no reason'}"
            f". A packet is not prepared for a tool that is not ready; "
            f"preparing one would invite an operator to open something "
            f"this machine cannot vouch for")

    if pin.capability == wrap.CAPABILITY:
        written = wrap.prepare_wrap_attempt(
            root, manifest_path, str(attempt_id), operator=packet.operator)
    else:
        written = zbrush.prepare_zbrush_attempt(
            root, manifest_path, str(attempt_id),
            defect_brief=packet.defect_brief or "", operator=packet.operator)
    return _result(
        "prepare", changes_made=True, route=route,
        capability=pin.capability, attempt_id=written.attempt.attempt_id,
        attempt_path=_rel(root, written.attempt.path),
        exchange_path=written.attempt.exchange_path,
        exchange_sha256=written.attempt.exchange_sha256,
        packet_path=_rel(root, written.path),
        observed_version=record.observation.observed_version)


# -------------------------------------------------------------- attempt


def attempt(repo_root, attempt_path, *, timeout_s: int | None = None) -> dict:
    """Run a prepared attempt's bound plan through `adapter.invoke`.

    The plan is reloaded from the attempt directory, so the caller names
    an attempt and nothing else: no executable, no argument vector, no
    environment. One attempt is one invocation; a second run is refused
    by the receipt already on disk.
    """
    root = _root(repo_root)
    attempt_root, _record = _attempt_at(root, attempt_path)
    plan = inv.load_plan(root, attempt_root)
    if plan.receipt_path.exists():
        raise GatewayRefused(
            f"attempt {plan.attempt.attempt_id!r} already carries a receipt "
            f"at {plan.receipt_path}; one attempt is one invocation and a "
            f"retry is a new attempt id")
    receipt = adapter.invoke(plan, timeout_s=timeout_s)
    return _result(
        "attempt", changes_made=True, route="adapter.invoke",
        attempt_id=plan.attempt.attempt_id,
        attempt_path=_rel(root, attempt_root),
        capability=plan.capability, **_receipt_summary(root, receipt))


# --------------------------------------------------------------- render


def render(repo_root, attempt_path, *, candidate_role: str,
           tile: int = boards_mod.DEFAULT_TILE) -> dict:
    """Render matched clay and wireframe boards for an invocation attempt.

    The INPUT is the mesh the bound plan handed the tool (`--input` in
    its argument vector, which is a declared exchange artifact); the
    CANDIDATE is the receipt artifact with `candidate_role`. Both are
    resolved from the attempt -- nothing is taken from a caller but the
    role name -- and the boards receipt binds the boards to both digests,
    which `seal` and `verify` re-check. One render per attempt.
    """
    root = _root(repo_root)
    attempt_root, record = _attempt_at(root, attempt_path)
    plan = inv.load_plan(root, attempt_root)
    receipt = inv.read_receipt(root, attempt_root)
    if receipt.outcome != inv.COMPLETED:
        raise GatewayRefused(
            f"attempt {record.attempt_id!r} is {receipt.outcome}, not "
            f"COMPLETED; there is no candidate to render")
    produced = {row.role: row for row in receipt.artifacts}
    if candidate_role not in produced:
        raise GatewayRefused(
            f"the receipt of attempt {record.attempt_id!r} measured roles "
            f"{sorted(produced)} and no {candidate_role!r}")
    argv = list(plan.argv)
    flag = next((f for f in ("--input", "-i") if f in argv), None)
    if flag is None or argv.index(flag) + 1 >= len(argv):
        raise GatewayRefused(
            f"the bound plan of attempt {record.attempt_id!r} names no "
            f"--input / -i; the render stage frames its cameras from the tool's "
            f"input and cannot guess one")
    input_path = _contained(root, argv[argv.index(flag) + 1], "tool input")
    declared = {root / row.path for row in plan.inputs}
    if input_path.resolve() not in {p.resolve() for p in declared}:
        raise GatewayRefused(
            f"the plan's --input {input_path} is not one of its declared "
            f"exchange inputs; the boards are framed from sealed input only")
    written = boards_mod.render_matched_boards(
        root, attempt_root, input_mesh=input_path,
        candidate_mesh=root / produced[candidate_role].path, tile=tile)
    return _result(
        "render", changes_made=True,
        route="boards.render_matched_boards",
        attempt_id=record.attempt_id, attempt_path=_rel(root, attempt_root),
        capability=record.capability,
        boards_receipt=_rel(root, written.path),
        boards={role: row["path"] for role, row in written.boards.items()},
        renderer=written.document["renderer"],
        framed_from=written.document["framed_from"],
        what_this_is_not=boards_mod.WHAT_THIS_IS_NOT + ". " + WHAT_THIS_IS_NOT)


# ----------------------------------------------------------------- seal


def seal(repo_root, attempt_path, *, operator: str, topology_mode: str,
         authoring_note: str, surface_owners: Iterable[str] | None = None,
         files: Mapping[str, str | Path] | None = None) -> dict:
    """Seal an attempt's return.

    An attempt with a bound plan is an invocation, and `adapter.seal`
    seals exactly the artifacts its receipt measured; a `files` mapping
    is refused there because it would slide other bytes in under the
    receipt. An attempt with no plan is an operator's (Wrap, ZBrush) and
    `files` is required: the return manifest is built here and
    `attempts.seal_return` copies, re-hashes and seals.
    """
    root = _root(repo_root)
    attempt_root, record = _attempt_at(root, attempt_path)
    mode = str(topology_mode)
    if mode not in {m.value for m in TopologyMode}:
        raise GatewayRefused(
            f"topology_mode {topology_mode!r} is not one of "
            f"{[m.value for m in TopologyMode]}")
    if files is not None and not isinstance(files, Mapping):
        raise GatewayRefused(
            f"`files` must be a mapping of role -> path, not "
            f"{type(files).__name__}")

    has_plan = (attempt_root / inv.ADAPTER_DIRECTORY / inv.PLAN_NAME).is_file()
    if has_plan:
        if files is not None:
            raise GatewayRefused(
                f"attempt {record.attempt_id!r} is an invocation; the "
                f"adapter seals what its receipt measured and takes no "
                f"file list")
        plan = inv.load_plan(root, attempt_root)
        sealed = adapter.seal(
            plan, None, operator=str(operator), topology_mode=mode,
            authoring_note=str(authoring_note),
            surface_owners=surface_owners)
        route = "adapter.seal"
    else:
        if not files:
            raise GatewayRefused(
                f"attempt {record.attempt_id!r} has no bound plan, so it is "
                f"an operator's attempt and its return is the `files` "
                f"mapping; none was given")
        # every source is contained BEFORE anything is copied, so a
        # refusal leaves no partly-populated return directory
        resolved = {str(role): _contained(root, path, f"returned file {role!r}")
                    for role, path in files.items()}
        manifest = {
            "schema": adapter.RETURN_SCHEMA,
            "exchange_sha256": record.exchange_sha256,
            "attempt_id": record.attempt_id,
            "operator": str(operator),
            "topology_mode": mode,
            "authoring_note": str(authoring_note),
            "tool": record.capability,
        }
        if surface_owners is not None:
            manifest["surface_owners"] = list(surface_owners)
        sealed = attempts_mod.seal_return(record, manifest, resolved)
        route = "attempts.seal_return"

    document = json.loads(sealed.read_text(encoding="utf-8"))
    return _result(
        "seal", changes_made=True, route=route,
        attempt_id=record.attempt_id, attempt_path=_rel(root, attempt_root),
        return_path=_rel(root, sealed),
        return_sha256=sha256_file(sealed),
        artifacts={row["role"]: {"path": row["path"], "sha256": row["sha256"],
                                 "bytes": row["bytes"]}
                   for row in document["artifacts"]},
        review_images=list(document["review_images"]))


# --------------------------------------------------------------- verify


def verify(repo_root, attempt_path) -> dict:
    """Re-read a sealed attempt. Decide nothing else.

    An attempt with a receipt goes through `adapter.verify` (return,
    receipt and their correspondence). An attempt whose capability has
    its own verifier (Wrap, ZBrush) goes through that too, or instead
    when it is an operator's attempt with no receipt. An attempt with
    neither has nothing to be verified by and is refused.
    """
    root = _root(repo_root)
    attempt_root, record = _attempt_at(root, attempt_path)
    if not record.return_manifest_path.is_file():
        raise GatewayRefused(
            f"attempt {record.attempt_id!r} has no sealed return at "
            f"{record.return_manifest_path}; an unsealed attempt is work "
            f"in progress, not evidence")

    routes: list[str] = []
    checks: dict[str, Any] = {}
    artifacts_verified = 0

    has_receipt = (attempt_root / inv.ADAPTER_DIRECTORY
                   / inv.RECEIPT_NAME).is_file()
    if has_receipt:
        report = adapter.verify(root, attempt_root)
        routes.append("adapter.verify")
        checks["adapter.verify"] = {
            "verdict": report.verdict, "outcome": report.outcome,
            "artifacts_verified": report.artifacts_verified}
        artifacts_verified = report.artifacts_verified

    specific = CAPABILITY_VERIFIERS.get(record.capability)
    if specific is not None:
        name, module, attribute = specific
        checks[name] = getattr(module, attribute)(root, attempt_root)
        routes.append(name)

    if not routes:
        raise GatewayRefused(
            f"attempt {record.attempt_id!r} ({record.capability!r}) has no "
            f"invocation receipt and no capability-specific verifier; "
            f"there is nothing to verify it by")

    if not artifacts_verified:
        returned = attempts_mod.verify_return(root, record.return_manifest_path)
        artifacts_verified = len(returned["artifacts"])

    return _result(
        "verify", changes_made=False, verdict=adapter.VERIFIED,
        attempt_id=record.attempt_id, attempt_path=_rel(root, attempt_root),
        capability=record.capability, routes=routes, checks=checks,
        artifacts_verified=artifacts_verified,
        what_this_is_not=(
            "a visual approval, a promotion, a publishing step or a "
            "human-test claim. It says the declared files exist and hash "
            "to what the return and the receipt claim. " + WHAT_THIS_IS_NOT))


# -------------------------------------------------------------- compare


def compare(repo_root, attempt_path_a, attempt_path_b) -> dict:
    """Diff two sealed returns by artifact digest. Read-only.

    Both returns are re-hashed first (`attempts.verify_return`), so a
    comparison never reports on bytes that have drifted from their
    manifests. Roles present in both are `identical` or `differ`; the
    rest are `only_in_a` / `only_in_b`. A differing digest says the
    bytes differ and nothing about which looks right.
    """
    root = _root(repo_root)
    sides = {}
    for label, candidate in (("a", attempt_path_a), ("b", attempt_path_b)):
        attempt_root, record = _attempt_at(root, candidate)
        if not record.return_manifest_path.is_file():
            raise GatewayRefused(
                f"attempt {record.attempt_id!r} ({label}) has no sealed "
                f"return; compare takes two sealed returns")
        document = attempts_mod.verify_return(root, record.return_manifest_path)
        sides[label] = (attempt_root, record, document)

    (_root_a, record_a, doc_a), (_root_b, record_b, doc_b) = sides["a"], sides["b"]
    by_role_a = {row["role"]: row for row in doc_a["artifacts"]}
    by_role_b = {row["role"]: row for row in doc_b["artifacts"]}
    shared = sorted(set(by_role_a) & set(by_role_b))
    identical = [role for role in shared
                 if by_role_a[role]["sha256"] == by_role_b[role]["sha256"]]
    differ = [role for role in shared if role not in identical]

    return _result(
        "compare", changes_made=False,
        a={"attempt_id": record_a.attempt_id,
           "attempt_path": _rel(root, record_a.path),
           "exchange_sha256": record_a.exchange_sha256,
           "topology_mode": doc_a["topology_mode"],
           "artifacts": {role: {"sha256": row["sha256"], "bytes": row["bytes"]}
                         for role, row in by_role_a.items()}},
        b={"attempt_id": record_b.attempt_id,
           "attempt_path": _rel(root, record_b.path),
           "exchange_sha256": record_b.exchange_sha256,
           "topology_mode": doc_b["topology_mode"],
           "artifacts": {role: {"sha256": row["sha256"], "bytes": row["bytes"]}
                         for role, row in by_role_b.items()}},
        same_exchange=record_a.exchange_sha256 == record_b.exchange_sha256,
        same_topology_mode=doc_a["topology_mode"] == doc_b["topology_mode"],
        identical=identical, differ=differ,
        only_in_a=sorted(set(by_role_a) - set(by_role_b)),
        only_in_b=sorted(set(by_role_b) - set(by_role_a)),
        what_this_is_not=(
            "a visual comparison, a promotion, a publishing step or a "
            "human-test claim. Two digests differing says the bytes "
            "differ and nothing about which looks right. " + WHAT_THIS_IS_NOT))


# --------------------------------------------------------------- ingest


def ingest(repo_root, return_path, *, ingest_id: str, source_blend,
           output_blend, launcher: Callable[[IngestRequest], Any],
           live_state: LiveState | None = None) -> dict:
    """Authorize one sealed return for import and hand it to a launcher.

    `ingest.authorize_ingest` re-reads the return and its exchange and
    JOINS them against live state; an unverified return, a mission or
    lineage that is not the live one, an operation that is not open, an
    unready tool, duplicate surface owners, and an UNRESOLVED mission
    authority each refuse, all at once. With no `live_state`, the only
    live producer is used and today it reports UNRESOLVED for this
    repository, so the production path fails closed here exactly as it
    does in `authorize_production_ingest`.

    On authorization the gateway writes `<attempt>/ingest/<ingest_id>/
    authorization.json` (mode `x`; a re-run is a new id) and calls
    `launcher(IngestRequest)`. THE LAUNCHER STARTS BLENDER, under the
    existing capacity-one lease, running `IMPORTER`; this function does
    not. It opens neither `.blend`, and it reports the importer's receipt
    only if the launcher left one at `receipt_path` -- a launcher's
    return value is not the importer's measurement.
    """
    root = _root(repo_root)
    if not callable(launcher):
        raise GatewayRefused(
            f"the launcher must be a callable taking an IngestRequest, not "
            f"{type(launcher).__name__}; the gateway never runs a command "
            f"line and never starts Blender itself")
    if not str(ingest_id).strip():
        raise GatewayRefused("ingest_id must be a non-empty name")

    manifest_path = _contained(root, return_path, "return manifest")
    if manifest_path.name != attempts_mod.RETURN_MANIFEST \
            or not manifest_path.is_file():
        raise GatewayRefused(
            f"{manifest_path} is not a sealed return "
            f"({attempts_mod.RETURN_MANIFEST}); an unsealed attempt has "
            f"nothing to ingest")
    attempt_root, record = _attempt_at(root, manifest_path.parent)

    source = _contained(root, source_blend, "source .blend")
    if not source.is_file():
        raise GatewayRefused(f"source .blend does not exist: {source}")
    output = _contained(root, output_blend, "output .blend")
    if output.exists():
        raise GatewayRefused(
            f"output .blend already exists: {output}; nothing under a "
            f"build is overwritten, so a new ingest names a new output")

    ingest_dir = attempt_root / INGEST_DIRECTORY / str(ingest_id)
    if ingest_dir.exists():
        raise GatewayRefused(
            f"ingest {ingest_id!r} of attempt {record.attempt_id!r} already "
            f"exists at {ingest_dir}; a re-run is a new ingest id")

    state = live_state if live_state is not None \
        else ingest_mod.live_state_from_repository(root)
    if not isinstance(state, LiveState):
        raise GatewayRefused(
            f"live_state must be a LiveState, not {type(state).__name__}")
    authorization = ingest_mod.authorize_ingest(root, manifest_path, state)

    ingest_dir.mkdir(parents=True, exist_ok=False)
    authorization_path = write_json_exclusive(
        ingest_dir / AUTHORIZATION_NAME, asdict(authorization))
    receipt_path = ingest_dir / INGEST_RECEIPT_NAME
    request = IngestRequest(
        repo_root=root, importer=IMPORTER,
        authorization_path=authorization_path, authorization=authorization,
        source_blend=source, output_blend=output, receipt_path=receipt_path)

    launcher_result = launcher(request)

    importer_receipt = None
    if receipt_path.is_file():
        try:
            importer_receipt = json.loads(
                receipt_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as problem:
            importer_receipt = {"unreadable": f"{type(problem).__name__}: "
                                             f"{problem}"}

    return _result(
        "ingest", changes_made=True,
        route="ingest.authorize_ingest -> launcher",
        attempt_id=record.attempt_id, attempt_path=_rel(root, attempt_root),
        ingest_id=str(ingest_id),
        authorization_path=_rel(root, authorization_path),
        return_sha256=authorization.return_sha256,
        operation_id=authorization.operation_id,
        use_scope=authorization.use_scope,
        forbidden_downstream=list(authorization.forbidden_downstream),
        surface_owners=list(authorization.surface_owners),
        importer=str(IMPORTER),
        source_blend=_rel(root, source), output_blend=_rel(root, output),
        live_state_derived_from=list(state.derived_from),
        launcher_result=_plain(launcher_result),
        importer_receipt_present=importer_receipt is not None,
        importer_receipt=importer_receipt,
        output_blend_exists=output.exists(),
        what_this_is_not=(
            "a visual approval, a promotion, a publishing step or a "
            "human-test claim, and not an import either: the gateway "
            "authorized and handed off; only the importer's own receipt "
            "says what was written. " + WHAT_THIS_IS_NOT))


def _plain(value):
    """A launcher's return value, made JSON-safe without trusting it."""
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return repr(value)


# --------------------------------------------------------------- status


def status(repo_root, attempt_path) -> dict:
    """What an attempt directory contains, derived from disk. Read-only.

    The attempt record's `state` field is written once at creation and
    never updated; the seal is the presence of `return.json`. So the
    phase is DERIVED: OPEN with nothing bound, PREPARED with a plan or
    packet, INVOKED with a receipt, SEALED with a return. The recorded
    field is reported beside it and is never the answer.
    """
    root = _root(repo_root)
    attempt_root, record = _attempt_at(root, attempt_path)
    adapter_dir = attempt_root / inv.ADAPTER_DIRECTORY
    has_plan = (adapter_dir / inv.PLAN_NAME).is_file()
    has_receipt = (adapter_dir / inv.RECEIPT_NAME).is_file()
    has_packet = (attempt_root / wrap.PACKET_NAME).is_file()
    sealed = record.return_manifest_path.is_file()

    receipt_outcome = None
    receipt_problem = None
    if has_receipt:
        try:
            receipt_outcome = inv.read_receipt(root, attempt_root).outcome
        except DccContractError as problem:
            receipt_problem = str(problem)

    phase = OPEN
    if has_plan or has_packet:
        phase = PREPARED
    if has_receipt:
        phase = INVOKED
    if sealed:
        phase = SEALED

    ingest_dir = attempt_root / INGEST_DIRECTORY
    ingests = sorted(p.name for p in ingest_dir.iterdir()
                     if p.is_dir()) if ingest_dir.is_dir() else []

    return _result(
        "status", changes_made=False,
        attempt_id=record.attempt_id, attempt_path=_rel(root, attempt_root),
        capability=record.capability, exchange_path=record.exchange_path,
        exchange_sha256=record.exchange_sha256,
        recorded_state=record.state, phase=phase,
        has_plan=has_plan, has_packet=has_packet, has_receipt=has_receipt,
        receipt_outcome=receipt_outcome, receipt_problem=receipt_problem,
        sealed=sealed, ingests=ingests,
        why_derived=(
            "the recorded state is written once; the phase is read off "
            "the files that exist, because a record is not live state"))


# ---------------------------------------------------------------- table

#: Name -> function. Exactly `OPERATIONS`, asserted by test.
OPERATION_TABLE: dict[str, Callable[..., dict]] = {
    "capabilities": capabilities,
    "prepare": prepare,
    "attempt": attempt,
    "render": render,
    "seal": seal,
    "verify": verify,
    "compare": compare,
    "ingest": ingest,
    "status": status,
}

assert tuple(OPERATION_TABLE) == OPERATIONS

__all__ = [
    "AUTHORIZATION_NAME", "GatewayRefused", "IMPORTER", "INGEST_DIRECTORY",
    "INGEST_RECEIPT_NAME", "IngestRequest", "InvocationSpec", "OPERATIONS",
    "OPERATION_TABLE", "PACKET_WRITERS", "PacketSpec", "WHAT_THIS_IS_NOT",
    *OPERATIONS,
]
