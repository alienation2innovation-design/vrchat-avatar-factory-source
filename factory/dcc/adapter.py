"""The generic external-tool adapter contract: five host-side phases.

    probe(pin)                 -> CapabilityRecord
    prepare(exchange, pin, ..) -> InvocationPlan
    invoke(plan)               -> InvocationReceipt
    seal(plan, receipt, ..)    -> Path            (return.json)
    verify(repo_root, attempt) -> VerificationReport

Every adapter for an external application -- unattended or interactive,
open source or proprietary -- speaks this interface, and NONE of the
phases installs, downloads, signs in, accepts terms or spends. `probe`
is `factory.dcc.capabilities.probe_one` with the executable's digest
measured beside it; `prepare` verifies the exchange, opens an attempt
through `factory.dcc.attempts.create_attempt` and binds an
`InvocationPlan`; `invoke` is `factory.dcc.invocation.run_invocation`;
`seal` delegates to `attempts.seal_return`; `verify` delegates to
`attempts.verify_return` and adds the receipt's own re-validation and a
cross-check that the sealed return carries the very bytes the
invocation produced. There is one state model, the attempt's, and this
module adds no second one.

WHAT A SEAL REQUIRES. Only a `COMPLETED` receipt can be sealed. A
`FAILED` run has nothing to hand back; a `REFUSED` run is a forgery or
a containment breach and its bytes are evidence, not a return; and an
`OPERATOR_ACTION_REQUIRED` receipt is an interactive tool handing back
to a human -- it is not a failure, so nothing is retried, and it is not
an unattended success, so nothing is sealed. The human finishes the
work, and a NEW invocation measures the result.

An adapter cannot promote, approve, package, upload or request a
headset test. A verified return is an input to the next stage, not a
verdict on anything.

Host-side only: nothing here imports the Blender Python module,
launches Blender or takes the writer lease.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from factory import techreg
from factory.dcc import boards as boards_mod
from factory.dcc import invocation as inv
from factory.dcc.attempts import (AttemptRecord, create_attempt,
                                  read_attempt, seal_return, verify_return)
from factory.dcc.capabilities import ToolPin, probe_one
from factory.dcc.exchange import sha256_file, verify_exchange
from factory.dcc.model import (DccContractError, ToolObservation, ToolState,
                               TopologyMode)

#: The contract, in order. A test asserts each name is callable here.
PHASES = ("probe", "prepare", "invoke", "seal", "verify")

RETURN_SCHEMA = "af-dcc-return/1"
VERIFIED = "VERIFIED"


# --------------------------------------------------------------- values


@dataclass(frozen=True)
class CapabilityRecord:
    """A probe's observation plus the executable's measured digest.

    `executable_sha256` is None whenever the executable was not found;
    it is a MEASUREMENT of the file at the pinned path, never a value
    copied from the pin or the registry. `declared_sha256` is the pin's
    declaration, and `identity` says whether the two agree: MATCH,
    MISMATCH, or UNMEASURED when there was nothing to read. `prepare`
    never takes a digest from anyone; it re-measures against the pin.
    """

    observation: ToolObservation
    executable_sha256: str | None
    declared_sha256: str | None = None

    @property
    def identity(self) -> str:
        if self.executable_sha256 is None or not self.declared_sha256:
            return "UNMEASURED"
        return "MATCH" if self.executable_sha256 == self.declared_sha256 \
            else "MISMATCH"

    @property
    def ready(self) -> bool:
        return self.observation.state is ToolState.READY


@dataclass(frozen=True)
class VerificationReport:
    """What `verify` re-read. `verdict` is VERIFIED or the call raised."""

    verdict: str
    attempt_id: str
    outcome: str
    artifacts_verified: int
    return_manifest: dict
    receipt: dict


# ---------------------------------------------------------------- probe


def probe(pin: ToolPin,
          registry_path: str | Path = techreg.DEFAULT_REGISTRY_PATH,
          runner: Callable[[list[str]], Any] | None = None, *,
          exists: Callable[[Path], bool] | None = None) -> CapabilityRecord:
    """Observe one tool, read-only, and measure its executable's digest.

    Everything the capability probe refuses is refused here unchanged:
    an unconfigured pin, a missing executable, an unread licence, a
    version that is not the pinned one. The digest is measured only
    when the file exists, and the probe never starts anything unless a
    version reader is supplied.
    """
    observation = probe_one(pin, registry_path, runner, exists=exists)
    digest = None
    if pin.configured and pin.exe is not None and Path(pin.exe).is_file() \
            and not inv.has_reparse_point(pin.exe):
        digest = sha256_file(pin.exe)
    return CapabilityRecord(observation=observation, executable_sha256=digest,
                            declared_sha256=pin.exe_sha256)


# -------------------------------------------------------------- prepare


def prepare(repo_root, exchange_path, pin: ToolPin, *, attempt_id: str,
            argv: Iterable[str] | Callable[[AttemptRecord], Iterable[str]],
            environment_allowlist: Iterable[str],
            inputs: Iterable[str], outputs: Mapping[str, str],
            timeout_s: int | None = None) -> inv.InvocationPlan:
    """Verify the exchange, open the attempt, bind the plan.

    `argv` may be a callable taking the freshly opened `AttemptRecord`,
    because an argument vector usually names output paths inside the
    attempt and the attempt does not exist until this phase opens it.
    Everything that can be refused WITHOUT an attempt -- an unconfigured
    pin, a missing digest, a floating version, a shell string -- is
    refused first, so a refused preparation leaves no half-open attempt
    namespace behind.
    """
    root = Path(repo_root).resolve()
    identity = inv.declare_executable(pin)        # the PIN's digest, only
    inv._measure_executable(identity, "prepare")
    if isinstance(argv, (str, bytes)):
        raise DccContractError(
            "argv is a shell string; the contract takes an argument VECTOR "
            "and never a command line")
    inv._names_only(environment_allowlist)
    if not isinstance(outputs, Mapping) or not outputs:
        raise DccContractError(
            "a plan declares at least one output as {role: relative path}")

    manifest_path = inv.contained(root, exchange_path, "exchange manifest")
    verify_exchange(root, manifest_path)
    attempt = create_attempt(root, manifest_path, pin.capability, attempt_id)
    vector = argv(attempt) if callable(argv) else argv
    return inv.plan_invocation(
        root, attempt, pin, argv=vector,
        environment_allowlist=environment_allowlist, inputs=inputs,
        outputs=outputs, timeout_s=timeout_s)


# --------------------------------------------------------------- invoke


def invoke(plan: inv.InvocationPlan, *, timeout_s: int | None = None
           ) -> inv.InvocationReceipt:
    """Run the plan and write the receipt. See `invocation` for what
    raises before launch and what is recorded as REFUSED after it."""
    if not isinstance(plan, inv.InvocationPlan):
        raise DccContractError(
            f"invoke takes an InvocationPlan (from prepare or load_plan), "
            f"not {type(plan).__name__}")
    return inv.run_invocation(plan, timeout_s=timeout_s)


# ----------------------------------------------------------------- seal


def seal(plan: inv.InvocationPlan, receipt: inv.InvocationReceipt | None = None,
         *, operator: str, topology_mode: str, authoring_note: str,
         surface_owners: Iterable[str] | None = None) -> Path:
    """Seal a COMPLETED invocation's artifacts as the attempt's return.

    The return manifest names the exchange by digest and the attempt by
    id (both refused by `seal_return` if wrong), carries the capability
    as `tool` and the OBSERVED version as `tool_version`, and lists the
    receipt's artifacts by role. `seal_return` copies the bytes into
    `return/`, re-hashes them and writes `return.json` last, with mode
    `x`.
    """
    if receipt is None:
        receipt = inv.read_receipt(plan.repo_root, plan.attempt.path)
    if receipt.document["attempt_id"] != plan.attempt.attempt_id:
        raise DccContractError(
            f"this receipt belongs to attempt "
            f"{receipt.document['attempt_id']!r} and the plan is attempt "
            f"{plan.attempt.attempt_id!r}; a return is sealed from its own "
            f"invocation")
    if receipt.path != plan.receipt_path:
        raise DccContractError(
            f"the receipt at {receipt.path} is not this attempt's receipt "
            f"{plan.receipt_path}")

    outcome = receipt.outcome
    if outcome == inv.OPERATOR_ACTION_REQUIRED:
        raise DccContractError(
            f"attempt {plan.attempt.attempt_id!r} is OPERATOR_ACTION_REQUIRED: "
            f"an interactive tool handed back to a human. That is not a "
            f"failure and it is not an unattended success, so nothing is "
            f"sealed from it; the operator finishes the work and a NEW "
            f"invocation measures the result. Instruction: "
            f"{receipt.operator_instruction}")
    if outcome != inv.COMPLETED:
        raise DccContractError(
            f"attempt {plan.attempt.attempt_id!r} is {outcome}, not "
            f"COMPLETED; only a completed invocation has a return to seal. "
            f"Refusals: {list(receipt.refusals)}")

    mode = str(topology_mode)
    if mode not in {m.value for m in TopologyMode}:
        raise DccContractError(
            f"topology_mode {topology_mode!r} is not one of "
            f"{[m.value for m in TopologyMode]}")

    manifest = {
        "schema": RETURN_SCHEMA,
        "exchange_sha256": plan.attempt.exchange_sha256,
        "attempt_id": plan.attempt.attempt_id,
        "operator": str(operator),
        "topology_mode": mode,
        "authoring_note": str(authoring_note),
        "tool": plan.capability,
        "tool_version": receipt.document["executable"]["version"],
    }
    if surface_owners is not None:
        manifest["surface_owners"] = list(surface_owners)

    files = {row.role: plan.repo_root / row.path for row in receipt.artifacts}
    if not files:
        raise DccContractError(
            f"attempt {plan.attempt.attempt_id!r} completed with no "
            f"artifacts on its receipt; there is nothing to seal")

    # FACTORY-RENDERED BOARDS travel with the return only when their
    # receipt binds them to the bytes THIS invocation produced and the
    # exchange sealed. The tool never supplies its own review evidence.
    boards = boards_mod.read_boards_receipt(plan.repo_root, plan.attempt)
    if boards is not None:
        boards_mod.check_boards_bound_to(
            boards,
            candidate_digests=[row.sha256 for row in receipt.artifacts],
            input_digests=[row.sha256 for row in plan.inputs])
        for role, row in boards.boards.items():
            if role in files:
                raise DccContractError(
                    f"board role {role!r} collides with an invocation artifact; "
                    f"a tool output may not be named like a factory board")
            files[role] = plan.repo_root / row["path"]
    return seal_return(plan.attempt, manifest, files)


# --------------------------------------------------------------- verify


def verify(repo_root, attempt_path) -> VerificationReport:
    """Re-read everything: the sealed return, the receipt, and the
    correspondence between them. Any divergence raises.

    `verify_return` re-hashes the copies in `return/`; `verify_receipt`
    re-hashes the tool's originals in `work/` and the stdout/stderr
    captures. Then each returned artifact must carry the digest the
    receipt measured for the same role -- a return whose manifest and
    files agree with each other but not with the receipt is a different
    file slid in after the invocation.
    """
    root = Path(repo_root).resolve()
    attempt_root = inv.contained(root, attempt_path, "attempt root")
    attempt = read_attempt(root, attempt_root)

    receipt = inv.verify_receipt(root, attempt_root)
    if receipt["outcome"] != inv.COMPLETED:
        raise DccContractError(
            f"attempt {attempt.attempt_id!r} is {receipt['outcome']}, not "
            f"COMPLETED; there is no verified return for a run that did "
            f"not complete")
    if not attempt.return_manifest_path.is_file():
        raise DccContractError(
            f"attempt {attempt.attempt_id!r} has no sealed return at "
            f"{attempt.return_manifest_path}")
    return_manifest = verify_return(root, attempt.return_manifest_path)

    if return_manifest["exchange_sha256"] != attempt.exchange_sha256:
        raise DccContractError(
            f"the return names exchange {return_manifest['exchange_sha256']} "
            f"and the attempt was opened against {attempt.exchange_sha256}")
    if return_manifest["exchange_sha256"] != receipt["input_manifest_sha256"]:
        raise DccContractError(
            "the return and the receipt name different input manifests")
    if return_manifest["attempt_id"] != receipt["attempt_id"]:
        raise DccContractError(
            "the return and the receipt name different attempts")

    measured = {row["role"]: row for row in receipt["artifacts"]}
    returned = {row["role"]: row for row in return_manifest["artifacts"]}

    # factory boards, if the attempt was rendered: bound to the receipt's
    # candidate bytes and the exchange's input bytes, and each returned
    # board must hash to what the boards receipt recorded
    boards = boards_mod.read_boards_receipt(root, attempt)
    expected_boards: dict[str, dict] = {}
    if boards is not None:
        plan = inv.load_plan(root, attempt_root)
        boards_mod.check_boards_bound_to(
            boards, candidate_digests=[row["sha256"] for row in receipt["artifacts"]],
            input_digests=[row.sha256 for row in plan.inputs])
        expected_boards = boards.boards

    if set(returned) != set(measured) | set(expected_boards):
        raise DccContractError(
            f"the return carries roles {sorted(returned)} and the receipt "
            f"measured {sorted(measured)}"
            + (f" plus factory boards {sorted(expected_boards)}" if expected_boards
               else "")
            + "; a return is exactly what the invocation produced"
            + (" and what the factory rendered from it" if expected_boards else ""))
    for role, row in returned.items():
        want = measured.get(role) or expected_boards.get(role)
        if (row["sha256"], row["bytes"]) != (want["sha256"], want["bytes"]):
            raise DccContractError(
                f"returned artifact {role!r} is {row['sha256']} "
                f"({row['bytes']} bytes) and the "
                f"{'receipt measured' if role in measured else 'boards receipt recorded'} "
                f"{want['sha256']} ({want['bytes']} bytes); the return does not "
                f"carry the bytes that were measured")

    return VerificationReport(
        verdict=VERIFIED, attempt_id=attempt.attempt_id,
        outcome=receipt["outcome"], artifacts_verified=len(returned),
        return_manifest=return_manifest, receipt=receipt)
