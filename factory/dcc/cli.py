"""`factory dcc` -- the professional DCC capability and exchange workflow.

READ-ONLY WHERE IT CAN BE. `status` probes without starting anything and
says so in its own output; `verify-return` re-reads bytes and decides
nothing. The two verbs that write -- `prepare` and `seal-return` -- write
only inside an attempt namespace, and both refuse before they spend an
attempt id.

THERE IS NO APPROVE VERB, AND THERE IS NO SHOWN VERB. Not omitted for
later: a CLI that can record a visual approval is a CLI through which an
agent can record one, and `agent_authored_shown_claim` is a named
regression class in this repository precisely because the agent writing
the record is the same agent whose compliance the record would prove.
Gary judges appearance, and he does it by looking.

EXIT CODES, stable and narrow:

    0   the technical operation completed
    1   refused, or a tool is not ready -- a STATE, not a crash
    2   usage or internal error

`1` is the interesting one. Neither Faceform Wrap nor ZBrush is
installed, their licences are unread, and the registry caps them at
RESEARCH; `status` therefore exits 1 on a clean machine and that is the
correct answer, not a failure to fix.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from factory.dcc.model import DccContractError
from factory.dcc.schema import REPO_ROOT

#: Every verb this CLI has. The absence of `approve` and `shown` is
#: asserted by test, so adding one is a deliberate edit to a list that
#: says why it is closed.
COMMANDS = ("status", "prepare", "seal-return", "verify-return",
            "pilot-status", "gateway")

OK, REFUSED, USAGE = 0, 1, 2


def command_names() -> tuple:
    return COMMANDS


def _emit(payload: dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return
    for key, value in sorted(payload.items()):
        print(f"{key}: {value}")


# ---------------------------------------------------------------- status


def status(args) -> int:
    """Probe every pinned tool. Start nothing, change nothing."""
    from factory.dcc import capabilities

    observations = capabilities.probe_all()
    rows = []
    for observed in observations:
        rows.append({
            "capability": observed.capability,
            "technology_id": observed.technology_id,
            "state": observed.state.value,
            "mode": observed.mode,
            "use_scope": observed.use_scope,
            "observed_version": observed.observed_version,
            "reasons": list(observed.reasons),
        })
    ready = [r for r in rows if r["state"] == "READY"]
    payload = {
        "tools": rows,
        "ready_count": len(ready),
        "changes_made": False,
        "what_this_probe_did_not_do": (
            "start any program, install anything, accept any terms, sign "
            "into anything or spend anything. A file on disk is not a "
            "verified version and an unread licence is not a clearance"),
    }
    _emit(payload, args.json)
    return OK if ready else REFUSED


# --------------------------------------------------------------- prepare


def _require_ready(capability: str) -> list:
    from factory.dcc import capabilities

    pins = capabilities.load_pins()
    if capability not in pins:
        raise DccContractError(
            f"{capability!r} is not pinned in {capabilities.DEFAULT_CONFIG_PATH}; "
            f"an unpinned tool is refused, never skipped")
    observed = capabilities.probe_one(pins[capability])
    if observed.state.value != "READY":
        return [f"{capability} is {observed.state.value}", *observed.reasons]
    return []


def prepare(args) -> int:
    """Write an operator packet for one interactive tool."""
    capability = {"wrap": "faceform-wrap",
                  "zbrush": "zbrush"}.get(args.tool, args.tool)
    problems = _require_ready(capability)
    if problems:
        _emit({"refused": True, "capability": capability,
               "reasons": problems,
               "why": "a packet is not prepared for a tool that is not "
                      "ready; preparing one would invite an operator to "
                      "open something this machine cannot vouch for"},
              args.json)
        return REFUSED

    if capability == "faceform-wrap":
        from factory.dcc.wrap import prepare_wrap_attempt

        packet = prepare_wrap_attempt(REPO_ROOT, args.exchange, args.attempt)
    else:
        from factory.dcc.zbrush import prepare_zbrush_attempt

        packet = prepare_zbrush_attempt(REPO_ROOT, args.exchange,
                                        args.attempt,
                                        defect_brief=args.defect or "")
    _emit({"packet": str(packet.path), "attempt_id": packet.attempt.attempt_id,
           "capability": capability, "changes_made": True}, args.json)
    return OK


# ---------------------------------------------------------- verify-return


def verify_return_command(args) -> int:
    """Re-read every byte a return claims. Decide nothing else."""
    if args.tool in ("wrap", "faceform-wrap"):
        from factory.dcc.wrap import verify_wrap_return as verify
    else:
        from factory.dcc.zbrush import verify_zbrush_return as verify

    result = verify(REPO_ROOT, args.attempt_path)
    result["changes_made"] = False
    result["what_this_is_not"] = (
        "a visual approval. It says the declared files exist, hash to "
        "what the return claims, and satisfy the declared topology mode")
    _emit(result, args.json)
    return OK


# ---------------------------------------------------------- pilot-status


def pilot_status(args) -> int:
    """Where the AF-DCC pilot actually is. Derived, never asserted."""
    contract = (REPO_ROOT / "contracts" / "pipeline"
                / "professional-dcc-pilot.json")
    dag = REPO_ROOT / "agents" / "dag" / "af-dcc.json"
    payload = {
        "contract": str(contract) if contract.is_file() else None,
        "dag": str(dag) if dag.is_file() else None,
        "changes_made": False,
        "repository_workflow_authority": "UNRESOLVED",
        "why": (
            "this command reports the PILOT. It does not and may not "
            "claim repository-wide workflow authority is resolved; that "
            "is a separate measurement taken by the workflow compiler, "
            "and it was FAIL before this work and is not fixed by it"),
        "visual_approval": "NEVER GRANTED HERE. Gary judges appearance",
    }
    if contract.is_file():
        document = json.loads(contract.read_text(encoding="utf-8"))
        payload["declared_nodes"] = [n["node_id"] for n in
                                     document.get("nodes", [])]
        payload["planned_nodes"] = [n["node_id"] for n in
                                    document.get("planned_nodes", [])]
        payload["why_planned_are_not_declared"] = (
            "a stage that has never run has no evidence and cannot "
            "round-trip; declaring it would add an uncompiled stage "
            "and prove nothing")
    _emit(payload, args.json)
    return OK if contract.is_file() else REFUSED


# -------------------------------------------------------------- dispatch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="factory dcc",
        description="professional DCC capability and exchange workflow")
    parser.add_argument("--json", action="store_true",
                        help="emit JSON instead of lines")

    # `--json` is accepted on BOTH sides of the subcommand. Callers
    # write `dcc status --json` and a parser that only takes it before
    # the verb rejects the obvious spelling.
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--json", action="store_true",
                        help="emit JSON instead of lines")

    sub = parser.add_subparsers(dest="command")

    sub.add_parser("status", parents=[shared],
                   help="probe pinned tools; starts nothing")

    p_prepare = sub.add_parser("prepare", parents=[shared],
                               help="write an operator packet")
    p_prepare.add_argument("tool", choices=["wrap", "zbrush"])
    p_prepare.add_argument("exchange")
    p_prepare.add_argument("--attempt", required=True)
    p_prepare.add_argument("--defect", default=None,
                           help="the specific visible defect (zbrush)")

    p_seal = sub.add_parser("seal-return", parents=[shared], help="seal a return into an attempt")
    p_seal.add_argument("attempt_path")
    p_seal.add_argument("--manifest", required=True)

    p_verify = sub.add_parser("verify-return", parents=[shared],
                              help="re-read a sealed return's bytes")
    p_verify.add_argument("tool", choices=["wrap", "zbrush"])
    p_verify.add_argument("attempt_path")

    sub.add_parser("pilot-status", parents=[shared], help="where the AF-DCC pilot is")

    p_gateway = sub.add_parser(
        "gateway", parents=[shared],
        help="the typed DCC gateway (capabilities|prepare|attempt|render|"
             "seal|verify|compare|ingest|status); tools/af/dcc.py")
    p_gateway.add_argument("gateway_args", nargs=argparse.REMAINDER,
                           help="gateway operation and options")
    return parser


def gateway_command(args) -> int:
    """`factory dcc gateway <operation> ...` -> `tools/af/dcc.py`.

    Loaded by path because `tools/` is not a package (the same route
    `factory/avatar/cli.py` takes to `tools/lb_vrclog.py`). The nine
    operations and their dispatch live THERE, beside the one leased
    launcher `ingest` needs; this verb adds no operation of its own.
    """
    import importlib.util

    path = REPO_ROOT / "tools" / "af" / "dcc.py"
    spec = importlib.util.spec_from_file_location("af_dcc", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rest = list(args.gateway_args)
    if args.json and "--json" not in rest:
        rest.append("--json")
    return module.main(rest)


def seal_return_command(args) -> int:
    from factory.dcc.attempts import read_attempt, seal_return

    attempt = read_attempt(REPO_ROOT, args.attempt_path)
    document = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    files = {role: Path(path) for role, path
             in document.pop("files", {}).items()}
    sealed = seal_return(attempt, document, files)
    _emit({"sealed": str(sealed), "attempt_id": attempt.attempt_id,
           "changes_made": True}, args.json)
    return OK


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(
        list(argv) if argv is not None else sys.argv[1:])
    if not args.command:
        parser.print_help()
        return USAGE

    handlers = {
        "status": status,
        "prepare": prepare,
        "seal-return": seal_return_command,
        "verify-return": verify_return_command,
        "pilot-status": pilot_status,
        "gateway": gateway_command,
    }
    try:
        return handlers[args.command](args)
    except DccContractError as refusal:
        _emit({"refused": True, "reason": str(refusal)},
              getattr(args, "json", False))
        return REFUSED
    except (OSError, ValueError, KeyError) as problem:
        print(json.dumps({"status": "error",
                          "message": f"{type(problem).__name__}: {problem}"}))
        return USAGE
