"""`af dcc` -- the typed DCC gateway on the command line.

NINE VERBS, AND THEY ARE THE GATEWAY'S NINE. `capabilities`, `prepare`,
`attempt`, `render`, `seal`, `verify`, `compare`, `ingest` and `status` are
`factory.dcc.gateway.OPERATIONS`, dispatched by looking the verb up in
`gateway.OPERATION_TABLE` -- so a verb this file offers is a function
that module exports and nothing else, and a test proves the two lists
are the same tuple. There is no `run`, `execute`, `shell` or `python`
verb, no `install`, `login`, `purchase` or `accept-terms`, no
`save-blend`, and no `approve`, `shown`, `promote` or `publish`. Not
omitted for later: a CLI that can record an approval is a CLI through
which an agent can record one.

TYPED ARGUMENTS, NOT COMMAND LINES. A plan for an unattended tool comes
from a JSON spec whose keys are CLOSED and whose `argv` is a list; a
string where a vector belongs is refused by the gateway before an
attempt is opened. Every path is contained under the repository by the
gateway (`invocation.contained`, resolved, junctions walked) -- this
file passes paths through and containment happens once, in one place.

THE ONE THING THIS FILE DOES THAT THE GATEWAY DOES NOT: `ingest` needs
Blender started, and the gateway is host-side by construction and never
starts anything. So `ingest` here is a LAUNCHER in the sense
`factory/supervisor/census.py` measures: it takes the capacity-one
`WriterLease` and spawns the pinned Blender through the shared
`attest.spawn_blender`, which stamps the transaction token the importer
refuses to run without. It launches exactly one script,
`blender_scripts/authoring/dcc_ingest.py`, and refuses an
`IngestRequest` naming any other -- a launcher that runs whatever it is
handed is the generic-runner shape this repository has already paid
for. That is not a second Blender writer: it is the sanctioned way to
run the only one, and `tests/unit/mcp/test_dcc_boundary.py` pins that
the lease is taken here, once, for that script.

EXIT CODES: 0 completed, 1 refused (a STATE -- an unready tool, an
unverified return, a path outside the repository), 2 usage. A refusal
prints the reason as JSON and the gateway's `changes_made` tells the
caller whether anything was written before it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.dcc import gateway  # noqa: E402
from factory.dcc.model import DccContractError  # noqa: E402

OK, REFUSED, USAGE = 0, 1, 2

#: The only script `ingest` will ever launch, in the exact shape the
#: launcher census resolves (`census.SCRIPT_CONST_RE`: a module-level
#: constant built from REPO_ROOT and string parts). The gateway's
#: `IMPORTER` is this same path; the launcher refuses any other.
IMPORTER = REPO_ROOT / "blender_scripts" / "authoring" / "dcc_ingest.py"
IMPORTER_REL = IMPORTER.relative_to(REPO_ROOT).as_posix()

#: Closed key set for a `prepare --spec` file. Anything else is refused
#: by name, so a spec cannot smuggle a field the plan would not bind.
#: `executable_sha256` is NOT a key: the declared identity is the pin's
#: `exe_sha256`, and a spec that carries one is refused by name as a
#: caller override, not merely as an unknown key.
SPEC_KEYS = frozenset({"argv", "outputs", "inputs",
                       "environment_allowlist", "timeout_s"})
CALLER_OVERRIDE_KEYS = frozenset({"executable_sha256", "exe_sha256", "sha256"})

LAUNCHER = "tools/af/dcc.py"


def _emit(payload, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True, default=str))
        return
    for key, value in sorted(payload.items()):
        print(f"{key}: {value}")


def _refuse(reason: str, *, layer: str, as_json: bool) -> int:
    _emit({"refused": True, "layer": layer, "reason": reason,
           "what_this_is_not": gateway.WHAT_THIS_IS_NOT}, as_json)
    return REFUSED


# ------------------------------------------------------------ arguments


def _pin(capability: str, config_path):
    from factory.dcc import capabilities as caps

    pins = caps.load_pins(config_path or caps.DEFAULT_CONFIG_PATH)
    alias = {"wrap": "faceform-wrap"}.get(capability, capability)
    if alias not in pins:
        raise DccContractError(
            f"{capability!r} is not pinned in "
            f"{config_path or caps.DEFAULT_CONFIG_PATH}; an unpinned tool "
            f"is refused, never skipped")
    return pins[alias]


def _invocation_spec(path: str) -> gateway.InvocationSpec:
    spec_path = Path(path)
    try:
        document = json.loads(spec_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as problem:
        raise DccContractError(
            f"cannot read the plan spec at {spec_path}: {problem}") from None
    if not isinstance(document, dict):
        raise DccContractError("a plan spec is a JSON object")
    override = sorted(set(document) & CALLER_OVERRIDE_KEYS)
    if override:
        raise DccContractError(
            f"plan spec carries {override}: the executable's identity is "
            f"declared ONCE, as exe_sha256 in the pin file, and is never "
            f"taken from a caller. Remove it; the pin's declaration is "
            f"measured against the bytes at prepare, before launch and "
            f"after the run")
    unknown = sorted(set(document) - SPEC_KEYS)
    if unknown:
        raise DccContractError(
            f"plan spec carries keys outside the closed set: {unknown}; "
            f"allowed keys are {sorted(SPEC_KEYS)}")
    missing = sorted({"argv", "outputs"} - set(document))
    if missing:
        raise DccContractError(f"plan spec is missing {missing}")
    argv = document["argv"]
    if not isinstance(argv, list) or not all(isinstance(a, str) for a in argv):
        raise DccContractError(
            "plan spec `argv` must be a list of strings; a command line "
            "string is not an argument vector")
    return gateway.InvocationSpec(
        argv=argv,
        outputs=document["outputs"], inputs=document.get("inputs", ()),
        environment_allowlist=document.get("environment_allowlist", ()),
        timeout_s=document.get("timeout_s"))


def _role_files(pairs) -> dict | None:
    if not pairs:
        return None
    files = {}
    for pair in pairs:
        role, sep, path = pair.partition("=")
        if not sep or not role or not path:
            raise DccContractError(
                f"--file takes ROLE=PATH, not {pair!r}")
        files[role] = path
    return files


# ------------------------------------------------------------- launcher


def _leased_importer_launcher(request: gateway.IngestRequest,
                              *, timeout_s: int) -> dict:
    """Start the pinned Blender on the importer, under the lease.

    The gateway authorized and wrote `authorization.json`; this is the
    half it cannot do. The lease is held across the whole child run and
    released by the context manager whatever the child does. The
    importer's receipt is the importer's; this returns the process
    facts and where the attestation halves landed.
    """
    from factory.blender_locator import locate_blender
    from factory.supervisor import attest
    from factory.supervisor.lease import WriterLease

    expected = IMPORTER.resolve()
    if Path(request.importer).resolve() != expected:
        raise DccContractError(
            f"this launcher runs {IMPORTER_REL} and nothing else; the "
            f"request named {request.importer}")
    info = locate_blender()          # exact pinned version or raise
    ingest_dir = request.authorization_path.parent
    run_id = f"dcc-ingest-{ingest_dir.name}-{int(time.time())}"
    args = ["--authorization", str(request.authorization_path),
            "--source-blend", str(request.source_blend),
            "--output-blend", str(request.output_blend),
            "--receipt", str(request.receipt_path)]
    with WriterLease(REPO_ROOT, holder=f"af-dcc:ingest:{ingest_dir.name}"):
        proc, record, child_path = attest.spawn_blender(
            blender_exe=info.exe, script=expected, args=args,
            run_id=run_id, lane="af-dcc", stage="dcc_ingest",
            launcher=LAUNCHER, source_path=request.source_blend,
            out_dir=ingest_dir, repo_root=REPO_ROOT, timeout=timeout_s,
            extra={"importer": IMPORTER_REL,
                   "blender_version": info.version,
                   "blender_build_hash": info.build_hash})
    tail = (getattr(proc, "stdout_text", "") or "").splitlines()[-20:]
    return {
        "returncode": proc.returncode,
        "child_pid": record["child_pid"],
        "parent_attestation": str(ingest_dir / "dcc_ingest.parent-attestation.json"),
        "child_attestation": str(child_path),
        "child_attestation_present": Path(child_path).is_file(),
        "blender": str(info.exe), "blender_version": info.version,
        "stdout_tail": tail,
    }


# -------------------------------------------------------------- handlers


def _run_capabilities(args) -> dict:
    return gateway.OPERATION_TABLE["capabilities"](
        REPO_ROOT, config_path=args.config)


def _run_prepare(args) -> dict:
    pin = _pin(args.capability, args.config)
    invocation = _invocation_spec(args.spec) if args.spec else None
    packet = None
    if args.operator is not None or args.defect is not None:
        packet = gateway.PacketSpec(operator=args.operator,
                                    defect_brief=args.defect)
    return gateway.OPERATION_TABLE["prepare"](
        REPO_ROOT, args.exchange, pin, attempt_id=args.attempt,
        invocation=invocation, packet=packet)


def _run_attempt(args) -> dict:
    return gateway.OPERATION_TABLE["attempt"](
        REPO_ROOT, args.attempt_path, timeout_s=args.timeout)


def _run_render(args) -> dict:
    return gateway.OPERATION_TABLE["render"](
        REPO_ROOT, args.attempt_path, candidate_role=args.candidate_role,
        tile=args.tile)


def _run_seal(args) -> dict:
    return gateway.OPERATION_TABLE["seal"](
        REPO_ROOT, args.attempt_path, operator=args.operator,
        topology_mode=args.topology_mode, authoring_note=args.note,
        surface_owners=args.owner or None, files=_role_files(args.file))


def _run_verify(args) -> dict:
    return gateway.OPERATION_TABLE["verify"](REPO_ROOT, args.attempt_path)


def _run_compare(args) -> dict:
    return gateway.OPERATION_TABLE["compare"](
        REPO_ROOT, args.attempt_a, args.attempt_b)


def _run_ingest(args) -> dict:
    def launcher(request):
        return _leased_importer_launcher(request, timeout_s=args.timeout)

    return gateway.OPERATION_TABLE["ingest"](
        REPO_ROOT, args.return_manifest, ingest_id=args.ingest_id,
        source_blend=args.source_blend, output_blend=args.output_blend,
        launcher=launcher)


def _run_status(args) -> dict:
    return gateway.OPERATION_TABLE["status"](REPO_ROOT, args.attempt_path)


HANDLERS = {
    "capabilities": _run_capabilities,
    "prepare": _run_prepare,
    "attempt": _run_attempt,
    "render": _run_render,
    "seal": _run_seal,
    "verify": _run_verify,
    "compare": _run_compare,
    "ingest": _run_ingest,
    "status": _run_status,
}

assert tuple(HANDLERS) == gateway.OPERATIONS


def command_names() -> tuple:
    return gateway.OPERATIONS


# --------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="af dcc", description="the typed DCC gateway; nine verbs, "
                                    "each a gateway operation")
    parser.add_argument("--json", action="store_true")
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--json", action="store_true",
                        help="emit JSON instead of lines")
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("capabilities", parents=[shared],
                       help="probe every pinned tool; starts nothing")
    p.add_argument("--config", default=None,
                   help="pin file (default config/dcc-tools.toml)")

    p = sub.add_parser("prepare", parents=[shared],
                       help="open an attempt against a verified exchange")
    p.add_argument("capability")
    p.add_argument("exchange", help="exchange manifest path")
    p.add_argument("--attempt", required=True, help="new attempt id")
    p.add_argument("--config", default=None)
    p.add_argument("--spec", default=None,
                   help="JSON plan spec for an UNATTENDED tool "
                        f"(closed keys: {', '.join(sorted(SPEC_KEYS))})")
    p.add_argument("--operator", default=None,
                   help="who will drive an INTERACTIVE tool")
    p.add_argument("--defect", default=None,
                   help="the specific visible defect (ZBrush)")

    p = sub.add_parser("attempt", parents=[shared],
                       help="run a prepared attempt's bound plan")
    p.add_argument("attempt_path")
    p.add_argument("--timeout", type=int, default=None)

    p = sub.add_parser("render", parents=[shared],
                       help="factory-rendered matched clay/wireframe boards "
                            "of the tool's input and its candidate")
    p.add_argument("attempt_path")
    p.add_argument("--candidate-role", required=True,
                   help="receipt artifact role of the candidate mesh")
    p.add_argument("--tile", type=int, default=320)

    p = sub.add_parser("seal", parents=[shared],
                       help="seal an attempt's return")
    p.add_argument("attempt_path")
    p.add_argument("--operator", required=True)
    p.add_argument("--topology-mode", required=True)
    p.add_argument("--note", required=True, help="authoring note")
    p.add_argument("--owner", action="append", default=[],
                   help="surface owner (repeatable)")
    p.add_argument("--file", action="append", default=[],
                   help="ROLE=PATH for an operator's return (repeatable)")

    p = sub.add_parser("verify", parents=[shared],
                       help="re-read a sealed attempt's bytes")
    p.add_argument("attempt_path")

    p = sub.add_parser("compare", parents=[shared],
                       help="diff two sealed returns by digest")
    p.add_argument("attempt_a")
    p.add_argument("attempt_b")

    p = sub.add_parser("ingest", parents=[shared],
                       help="authorize a sealed return and run the "
                            "importer under the Blender lease")
    p.add_argument("return_manifest")
    p.add_argument("--ingest-id", required=True)
    p.add_argument("--source-blend", required=True)
    p.add_argument("--output-blend", required=True)
    p.add_argument("--timeout", type=int, default=3600)

    p = sub.add_parser("status", parents=[shared],
                       help="what an attempt directory contains")
    p.add_argument("attempt_path")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(
        list(argv) if argv is not None else sys.argv[1:])
    if not args.command:
        parser.print_help()
        return USAGE
    try:
        payload = HANDLERS[args.command](args)
    except DccContractError as problem:
        layer = ("gateway" if isinstance(problem, gateway.GatewayRefused)
                 else type(problem).__name__)
        return _refuse(str(problem), layer=layer, as_json=args.json)
    _emit(payload, args.json)
    if args.command == "capabilities" and not payload.get("ready_count"):
        return REFUSED
    return OK


if __name__ == "__main__":
    raise SystemExit(main())
